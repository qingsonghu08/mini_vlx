import datetime
import json
import os
import random
from pathlib import Path
from pprint import PrettyPrinter
from typing import Dict, Optional, Tuple, List

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
from torch import Tensor, nn
from torch.optim import AdamW
from hydra.utils import get_original_cwd


from simlingo_training.models.adaptors.adaptors import DrivingAdaptor, LanguageAdaptor, WaypointInputAdaptor, AdaptorList, DeltaAdaptor, DeltaAdaptorList, DeltaLanguageAdaptor, _gather_from_dict
from simlingo_training.models.utils import summarise_losses
from simlingo_training.utils.custom_types import (DrivingExample, DeltaExample, DrivingInput,
                                                DrivingLabel, DrivingOutput,
                                                TrainingOutput, DeltaInput, DeltaDrivingExample)


pprint = PrettyPrinter().pprint

def decode_uint8(encoded: torch.Tensor) -> List[str]:
    return [row.tobytes().decode("utf-8").rstrip("\0") for row in encoded.cpu().numpy()]

class NormZeroOne(nn.Module):
    def __init__(self, min_max: Tuple[float, float]):
        super().__init__()
        self.register_buffer("min_max", torch.tensor(min_max, dtype=torch.float), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """Normalise tensor to [0, 1] using values from min_max"""
        return (x - self.min_max[0]) / (self.min_max[1] - self.min_max[0])


class DrivingModel(pl.LightningModule):
    def __init__(
        self,
        cfg_data_module,
        processor,
        cache_dir,
        **cfg,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        for key, value in cfg.items():
            setattr(self, key, value)
            
        self.processor = processor
        
        self.prediction = {}
        
        self.predict_language = False #True
        
        self.cfg_data_module = cfg_data_module
        
        self.vision_model = hydra.utils.instantiate(
            self.vision_model,
            cfg_data_module=cfg_data_module,
            processor=self.processor,
            cache_dir=cache_dir,
            _recursive_=False
        )

        self.language_model = hydra.utils.instantiate(
            self.language_model,
            cache_dir=cache_dir,
            _recursive_=False
        )

        self.all_predictions = {}
        self.all_losses = {}
        
        driving = None
        driving = DrivingAdaptor(
            self.language_model.hidden_size, 
            speed_wps_mode=self.speed_wps_mode,
            predict_route_as_wps=self.predict_route_as_wps,
        )
        self.adaptors = AdaptorList(
            language=LanguageAdaptor(self.language_model),
            driving=driving,
        )

        for param in self.vision_model.parameters():
            param.requires_grad = False
        for param in self.adaptors.parameters():
            param.requires_grad = False

        # for output delta
        delta = DeltaAdaptor(
            self.language_model.hidden_size, 
            speed_wps_mode=self.speed_wps_mode,
            predict_route_as_wps=self.predict_route_as_wps,
        )

        # add lora adapter to language model

        self.delta_adaptors = DeltaAdaptorList(
            language=DeltaLanguageAdaptor(self.language_model),
            delta=delta,
        )

        self.wp_encoder = WaypointInputAdaptor(
            token_size=self.language_model.hidden_size,
            hidden_size=256,
            hidden_size2=512,
            # norm_layer=NormZeroOne(min_max=(-32.0, 32.0)),
        )
        for param in self.wp_encoder.parameters():
            param.requires_grad = False

        # for encode rough waypoints
        self.delta_wp_encoder = WaypointInputAdaptor(
            token_size=self.language_model.hidden_size,
            hidden_size=256,
            hidden_size2=512,
            # norm_layer=NormZeroOne(min_max=(-32.0, 32.0)),
        )

        self.delta_speed_wp_encoder = WaypointInputAdaptor(
            token_size=self.language_model.hidden_size,
            hidden_size=256,
            hidden_size2=512,
            # norm_layer=NormZeroOne(min_max=(-32.0, 32.0)),
        )
        print('Using PEFT model')

        self.load_state_dict(torch.load(self.default_base, map_location='cpu'), strict=False)

        from peft import get_peft_model
        from peft import LoraConfig, PeftModel

        peft_config = LoraConfig(
            inference_mode=False, 
            r=self.language_model.lora_r,
            lora_alpha=self.language_model.lora_alpha,
            lora_dropout=self.language_model.lora_dropout,
            target_modules="all-linear",
            init_lora_weights=True
        )
        # First convert to PEFT model with the default adapter
        self.language_model.model = get_peft_model(self.language_model.model, peft_config)
        self.language_model.model.print_trainable_parameters()

        if 'tokenizer' in self.processor.__dict__:
            self.tokenizer = self.processor.tokenizer
        else:
            self.tokenizer = self.processor
        
        # Curriculum learning: use teacher forcing in early epochs for stability
        # After curriculum_epochs, always use generated language (matches inference)
        # This avoids the issues with scheduled sampling (exposure bias, inconsistent training signal)
        self.use_curriculum = getattr(self, 'use_curriculum', False)
        self.curriculum_epochs = getattr(self, 'curriculum_epochs', 9)
        


    #     return self.speed_wps, self.route, self.language

    def forward(self,
        example: DeltaDrivingExample,
        return_language: Optional[bool] = None,
        prompt_ids: Optional[Tensor] = None,
    ) -> DrivingOutput:
        """
        Samples a trajectory from the model.
        """
        self.speed_wps, self.route, self.language = None, None, []

        driving_input = example.driving_input
        delta_input = example.delta_input

        #self.language_model.model.disable_adapter_layers()
        self.language_model.model.disable_adapter_layers()

        if driving_input is not None:
            with torch.no_grad():
                adaptor_dict = self.adaptors(example, inference=True)
                adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
                        adaptor_dict = adaptor_dict,
                        pixel_values = driving_input.camera_images,
                        placeholder_values = driving_input.prompt_inference.placeholder_values,
                        wp_encoder = self.wp_encoder,
                    )

                input_embeds_all = adaptor_dict["language_inputs"]
                attention_masks = adaptor_dict['language_inputs_mask']


        # predict rough route
        with torch.no_grad():
            #self.language_model.model.disable_adapter_layers()
            
            adaptor_features, adaptor_logits = self.forward_model(driving_input, adaptor_dict, use_inference_placeholder=True) # Already replaced placeholder tokens above
            outputs_by_adaptor = self.adaptors.split_outputs_by_adaptor(adaptor_dict, adaptor_features)
            predictions = self.adaptors.driving.get_predictions(outputs_by_adaptor['driving'])

            rough_speed_wps = predictions.get("speed_wps", None)
            rough_route = predictions.get("route", None)

            # Add Gaussian noise to rough predictions
            noise_sigma = getattr(self, 'noise_sigma', 1.0)  # Default to 0.0 (no noise) if not set
            if noise_sigma > 0.0:
                if rough_route is not None:
                    noise_route = torch.randn_like(rough_route) * noise_sigma
                    rough_route = rough_route + noise_route
                
                if rough_speed_wps is not None:
                    noise_speed = torch.randn_like(rough_speed_wps) * noise_sigma
                    rough_speed_wps = rough_speed_wps + noise_speed

            
            # if delta_input.rough is not None:
            #     for i in range(len(rough_route)):
            #         if delta_input.rough[i]:
            #             rough_route[i] = delta_input.rough_waypoints[i]
            #             rough_speed_wps[i] = delta_input.rough_speed_waypoints[i]

            # if delta_input.rough is not None: # efficient method
            #     rough_mask = torch.tensor(delta_input.rough, device=delta_input.rough_waypoints.device, dtype=torch.bool)
                
            #     # Convert predictions to tensors if they are lists
            #     if isinstance(rough_route, list):
            #         rough_route = torch.stack(rough_route) if len(rough_route) > 0 else delta_input.rough_waypoints
            #     if isinstance(rough_speed_wps, list):
            #         rough_speed_wps = torch.stack(rough_speed_wps) if len(rough_speed_wps) > 0 else delta_input.rough_speed_waypoints
                
            #     # Vectorized assignment: use delta_input values where rough_mask is True
            #     rough_route[rough_mask] = delta_input.rough_waypoints[rough_mask]
            #     rough_speed_wps[rough_mask] = delta_input.rough_speed_waypoints[rough_mask]
                
            #     # Convert back to list if needed (to match original format for DeltaInput)
            #     if isinstance(rough_route, torch.Tensor):
            #         rough_route = [rough_route[i] for i in range(rough_route.size(0))]
            #     if isinstance(rough_speed_wps, torch.Tensor):
            #         rough_speed_wps = [rough_speed_wps[i] for i in range(rough_speed_wps.size(0))]

        self.language_model.model.enable_adapter_layers()

        # encode waypoints and replace in prompt
        delta_input = DeltaInput(rough_waypoints=rough_route, rough_speed_waypoints=rough_speed_wps, delta_prompt=delta_input.delta_prompt, delta_prompt_inference=delta_input.delta_prompt_inference)
        if delta_input is not None:
            #delta_placeholder_values = {'<ORG_WAYPOINTS>': route.cpu().float().numpy(), '<ORG_SPEEDWAYPOINTS>': speed_wps.cpu().float().numpy()}
            delta_adaptor_dict = self.delta_adaptors(delta_input, inference=True)

            token_nr_key = self.tokenizer.convert_tokens_to_ids('<ORG_WAYPOINTS>')

            delta_adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
                        adaptor_dict = delta_adaptor_dict,
                        #pixel_values = driving_input.camera_images,
                        placeholder_values = [{token_nr_key: rough_route[i].squeeze(0).cpu().float().numpy()} for i in range(delta_input.rough_waypoints.shape[0])],
                        wp_encoder = self.delta_wp_encoder,
                    )
            token_nr_key = self.tokenizer.convert_tokens_to_ids('<ORG_SPEEDWAYPOINTS>')
            delta_adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
                        adaptor_dict = delta_adaptor_dict,
                        #pixel_values = driving_input.camera_images,
                        placeholder_values = [{token_nr_key: rough_speed_wps[i].squeeze(0).cpu().float().numpy()} for i in range(delta_input.rough_speed_waypoints.shape[0])],
                        wp_encoder = self.delta_speed_wp_encoder,
                    )
            delta_input_embeds_all = delta_adaptor_dict["language_inputs"]
            delta_attention_masks = delta_adaptor_dict['language_inputs_mask']

        #self.language_model.model.set_adapter("default")
        if self.predict_language:
            # per batch item because of padding
            for b_idx, (org_input_embed, org_attention_mask, delta_input_embed, delta_attention_mask) in enumerate(zip(input_embeds_all, attention_masks, delta_input_embeds_all, delta_attention_masks)):
                # concatenate input tokens with waypoint tokens
                org_input_embed = org_input_embed.unsqueeze(0)
                org_attention_mask = org_attention_mask.unsqueeze(0)
                delta_input_embed = delta_input_embed.unsqueeze(0)
                delta_attention_mask = delta_attention_mask.unsqueeze(0)

                input_embed = torch.concat([org_input_embed, delta_input_embed], dim=1)
                attention_mask = torch.concat([org_attention_mask, delta_attention_mask], dim=1)

                # Calculate position_ids for proper position encoding
                seq_len = input_embed.size(1)
                position_ids = torch.arange(seq_len, device=input_embed.device).unsqueeze(0).expand(input_embed.size(0), -1)

                if self.language_model.variant == 'OpenGVLab/InternVL2-4B':
                    eos = self.tokenizer.added_tokens_encoder['<|end|>']
                elif self.language_model.variant == 'OpenGVLab/InternVL2-2B':
                    eos = self.tokenizer.added_tokens_encoder['<|im_end|>']
                else:
                    eos = self.tokenizer.eos_token_id
                
                # Generate language (matching training)
                sampled_tokens, input_embeds = self.language_model.greedy_sample(
                    input_embed,
                    eos_token_id=eos,
                    max_new_tokens=100,
                    input_embed_matrix=self.delta_adaptors.language.embed_tokens.weight,
                    logit_matrix=self.delta_adaptors.language.lm_head.weight,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )

                delta_inputs_driving = self.delta_adaptors.driving(delta_input)
                input_embed_concat = torch.cat((input_embeds, delta_inputs_driving["inputs"][b_idx].unsqueeze(0)), dim=1)
                
                # Update attention mask for concatenated inputs
                driving_mask = delta_inputs_driving["inputs_mask"][b_idx].unsqueeze(0)
                # input_embeds now contains prompt + generated language, so we need to update mask
                generated_mask = torch.ones(input_embeds.size(1), device=input_embeds.device, dtype=torch.bool).unsqueeze(0)
                attention_mask_concat = torch.cat((generated_mask, driving_mask), dim=1)
                
                # Calculate position_ids for concatenated sequence
                seq_len_concat = input_embed_concat.size(1)
                position_ids_concat = torch.arange(seq_len_concat, device=input_embed_concat.device).unsqueeze(0)
                
                features, logits = self.language_model.forward(
                    input_embed_concat,
                    attention_mask=attention_mask_concat,
                    position_ids=position_ids_concat,
                )

                len_delta = delta_inputs_driving["inputs"].size(1)

                delta_features = features[:, -len_delta:]
                delta_logits = logits[:, -len_delta:]
                predictions = self.delta_adaptors.driving.get_predictions(delta_features, delta_logits)
                # insert new language tokens

                for k, v in predictions.items():
                    if v is not None:
                        if hasattr(self, k) and getattr(self, k) is not None:
                            if isinstance(v, torch.Tensor):
                                setattr(self, k, torch.cat((getattr(self, k), v), dim=0))
                            elif isinstance(v, list):
                                getattr(self, k).append(v)
                            else:
                                raise NotImplementedError(f"Type of {k} not supported")
                        else:
                            setattr(self, k, v)
                                
                self.language.append(self.tokenizer.batch_decode(sampled_tokens, skip_special_tokens=True)[0])
                #self.speed_wps = predictions['speed_wps']
                #self.route = predictions['route']
        else:
            delta_adaptor_features, delta_adaptor_logits = self.forward_delta_model(driving_input, delta_input, adaptor_dict, delta_adaptor_dict)
            outputs_by_delta_adaptor = self.delta_adaptors.split_outputs_by_adaptor(delta_adaptor_dict, delta_adaptor_features)
            predictions = self.delta_adaptors.driving.get_predictions(outputs_by_delta_adaptor['driving'])

            self.speed_wps = predictions['speed_wps'] # rough_speed_wps + 
            self.route = predictions['route'] # rough_route + 
            self.language = None

            # predict delta route
            # inputs_delta_waypoints = self.delta_wp_encoder(rough_route)
            # inputs_delta_speed_waypoints = self.delta_speed_wp_encoder(rough_speed_wps)
            # inputs_delta = torch.cat((inputs_delta_waypoints, inputs_delta_speed_waypoints), dim=1)

            # input_embed_concat = torch.cat((input_embeds_all, inputs_delta), dim=1)
            # features, logits = self.language_model.forward(input_embed_concat)

            # len_delta = inputs_delta.size(1)

            # delta_features = features[:, -len_delta:]
            # delta_logits = logits[:, -len_delta:]
            # predictions = self.delta_adaptors.delta.get_predictions(delta_features, delta_logits)

            # self.speed_wps = rough_speed_wps + predictions['delta_speed_wps']
            # self.route = rough_route + predictions['delta_route']
            # self.language = None

        # if self.predict_language:
        #     # per batch item because of padding
        #     for b_idx, (input_embed, attention_mask) in enumerate(zip(input_embeds_all, attention_masks)):
        #         input_embed = input_embed.unsqueeze(0)
        #         attention_mask = attention_mask.unsqueeze(0)
        #         if self.language_model.variant == 'OpenGVLab/InternVL2-4B':
        #             eos = self.tokenizer.added_tokens_encoder['<|end|>']
        #         elif self.language_model.variant == 'OpenGVLab/InternVL2-2B':
        #             eos = self.tokenizer.added_tokens_encoder['<|im_end|>']
        #         else:
        #             eos = self.tokenizer.eos_token_id

        #         # BUG: input_embeds, cot
        #         sampled_tokens, input_embeds = self.language_model.greedy_sample(
        #             input_embed,
        #             eos_token_id=eos,
        #             max_new_tokens=100,
        #             input_embed_matrix=self.adaptors.language.embed_tokens.weight,
        #             logit_matrix=self.adaptors.language.lm_head.weight,
        #             attention_mask=attention_mask,
        #             # position_ids=position_ids,
        #         )
                
        #         inputs_driving = self.adaptors.driving(driving_input)
        #         input_embed_concat = torch.cat((input_embeds, inputs_driving["inputs"][b_idx].unsqueeze(0)), dim=1)
        #         features, logits = self.language_model.forward(input_embed_concat)

        #         len_driving = inputs_driving["inputs"].size(1)

        #         driving_features = features[:, -len_driving:]
        #         driving_logits = logits[:, -len_driving:]
        #         predictions = self.adaptors.driving.get_predictions(driving_features, driving_logits)
                    
        #         for k, v in predictions.items():
        #             if v is not None:
        #                 if hasattr(self, k) and getattr(self, k) is not None:
        #                     if isinstance(v, torch.Tensor):
        #                         setattr(self, k, torch.cat((getattr(self, k), v), dim=0))
        #                     elif isinstance(v, list):
        #                         getattr(self, k).append(v)
        #                     else:
        #                         raise NotImplementedError(f"Type of {k} not supported")
        #                 else:
        #                     setattr(self, k, v)
                                
        #         self.language.append(self.tokenizer.batch_decode(sampled_tokens, skip_special_tokens=True)[0])
        # else:
        #     # single forward pass same as during training so we can use the same function
        #     adaptor_features, adaptor_logits = self.forward_model(driving_input, adaptor_dict)
        #     outputs_by_adaptor = self.adaptors.split_outputs_by_adaptor(adaptor_dict, adaptor_features)
        #     predictions = self.adaptors.driving.get_predictions(outputs_by_adaptor['driving'])

        #     for k, v in predictions.items():
        #         if v is not None:
        #             setattr(self, k, v)

        return self.speed_wps, self.route, self.language


    def forward_model(self, 
                      driving_input: DrivingInput, 
                      adaptor_dict: Dict, 
                      driving_labels: DrivingLabel = None,
                      use_inference_placeholder: bool = False,
                    #   language_embeds: Tensor = None
                      ) -> Tensor:
        """
        Forward model conditioned on the given driving input.
        
        Args:
            use_inference_placeholder: If True, use prompt_inference.placeholder_values (matching inference).
                                       If False, use prompt.placeholder_values (for training with full conversation).
        """
        
        # Only replace placeholder tokens if not already replaced
        # In forward_loss, we already replace them before calling forward_model when use_inference_placeholder=True
        if not use_inference_placeholder:
            adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
                adaptor_dict = adaptor_dict,
                pixel_values = driving_input.camera_images,
                placeholder_values = driving_input.prompt.placeholder_values,
                wp_encoder = self.wp_encoder,
            )

        position_ids = None
        adaptor_embeds = adaptor_dict["inputs"]
        adaptor_mask = adaptor_dict['inputs_mask']

        input_embeds = adaptor_embeds
        input_embeds = input_embeds.to(
            dtype=self.language_model.model.dtype
        )
        attention_mask = adaptor_mask

        outputs = self.language_model.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=input_embeds,
            output_hidden_states=True,
            return_dict=True,
        )
        features = outputs.hidden_states[-1]
        logits = outputs[0]

        vision_features, adaptor_features = features.split(
            [features.size(1) - adaptor_embeds.size(1), adaptor_embeds.size(1)], dim=1
        )
        vision_logits, adaptor_logits = logits.split(
            [logits.size(1) - adaptor_embeds.size(1), adaptor_embeds.size(1)], dim=1
        )
        return adaptor_features, adaptor_logits
    
    def forward_delta_model(self, 
                      driving_input: DrivingInput, 
                      delta_input: DeltaInput,
                      adaptor_dict: Dict, 
                      delta_adaptor_dict: Dict,
                      driving_labels: DrivingLabel = None,
                    #   language_embeds: Tensor = None
                      ) -> Tensor:
        """
        Forward model conditioned on the given driving input.
        """
        
        token_nr_key = self.tokenizer.convert_tokens_to_ids('<ORG_WAYPOINTS>')

        delta_adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
                    adaptor_dict = delta_adaptor_dict,
                    #pixel_values = driving_input.camera_images,
                    placeholder_values = [{token_nr_key: delta_input.rough_waypoints[i].squeeze(0).cpu().float().numpy()} for i in range(delta_input.rough_waypoints.shape[0])],
                    wp_encoder = self.delta_wp_encoder,
                )
        token_nr_key = self.tokenizer.convert_tokens_to_ids('<ORG_SPEEDWAYPOINTS>')
        delta_adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
                    adaptor_dict = delta_adaptor_dict,
                    #pixel_values = driving_input.camera_images,
                    placeholder_values = [{token_nr_key: delta_input.rough_speed_waypoints[i].squeeze(0).cpu().float().numpy()} for i in range(delta_input.rough_speed_waypoints.shape[0])],
                    wp_encoder = self.delta_speed_wp_encoder,
                )

        adaptor_embeds = adaptor_dict["language_inputs"]
        adaptor_mask = adaptor_dict['language_inputs_mask']
        delta_adaptor_embeds = delta_adaptor_dict["inputs"]
        delta_adaptor_mask = delta_adaptor_dict['inputs_mask']

        input_embeds = adaptor_embeds
        input_embeds = input_embeds.to(
            dtype=self.language_model.model.dtype
        )
        attention_mask = adaptor_mask

        delta_input_embeds = delta_adaptor_embeds
        delta_input_embeds = delta_input_embeds.to(
            dtype=self.language_model.model.dtype
        )
        delta_attention_mask = delta_adaptor_mask

        all_attention_mask = torch.concat([attention_mask, delta_attention_mask], dim=1)
        all_input_embeds = torch.concat([input_embeds, delta_input_embeds], dim=1)

        # Calculate position_ids for proper position encoding (matching forward and forward_loss)
        seq_len = all_input_embeds.size(1)
        position_ids = torch.arange(seq_len, device=all_input_embeds.device).unsqueeze(0).expand(all_input_embeds.size(0), -1)

        outputs = self.language_model.model(
            attention_mask=all_attention_mask,
            position_ids=position_ids,
            inputs_embeds=all_input_embeds,
            output_hidden_states=True,
            return_dict=True,
        )
        features = outputs.hidden_states[-1]
        logits = outputs[0]

        vision_features, adaptor_features, delta_adaptor_features = features.split(
            [features.size(1) - adaptor_embeds.size(1) - delta_adaptor_embeds.size(1), adaptor_embeds.size(1), delta_adaptor_embeds.size(1)], dim=1
        )
        vision_logits, adaptor_logits, delta_adaptor_logits = logits.split(
            [logits.size(1) - adaptor_embeds.size(1) - delta_adaptor_embeds.size(1), adaptor_embeds.size(1), delta_adaptor_embeds.size(1)], dim=1
        )
        return delta_adaptor_features, delta_adaptor_logits
    

    def forward_loss(self, example: DeltaDrivingExample, per_sample=False) -> TrainingOutput:
        """
        Forward pass of the model for a driving input, followed by
        computing the next token cross-entropy loss.
        
        This method now matches the inference flow:
        1. Generate rough trajectory (with adapter disabled)
        2. Generate language analysis (with adapter enabled, matching inference)
        3. Use generated language to refine trajectory
        4. Compute losses for both language and trajectory

        Args:
            driving_input: input to the vision encoder.
            text_ids: Text ids tensor of shape [B, T]. These are input to the model and used in the loss.
            text_mask: Text mask tensor of shape [B, T].
        """
        driving_input = example.driving_input
        delta_input = example.delta_input
        self.language_model.model.disable_adapter_layers()

        # Step 1: Get rough trajectory from delta_input (all samples use delta_input values， assumption: all delta_input.rough are True)
        rough_route = delta_input.rough_waypoints
        rough_speed_wps = delta_input.rough_speed_waypoints
        
        # Use inference=True to match inference context (only prompt, no answer)
        adaptor_dict = self.adaptors(example, inference=True)
        adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
            adaptor_dict=adaptor_dict,
            pixel_values=example.driving_input.camera_images,
            placeholder_values=example.driving_input.prompt_inference.placeholder_values,
            wp_encoder=self.wp_encoder,
        )
            
        # Step 2: Enable adapter and prepare delta input (matching inference)
        self.language_model.model.enable_adapter_layers()
        delta_input = DeltaInput(rough_waypoints=rough_route, rough_speed_waypoints=rough_speed_wps, delta_prompt=delta_input.delta_prompt, delta_prompt_inference=delta_input.delta_prompt_inference)

        # Step 3: Generate language analysis (matching inference flow)
        # Use curriculum learning: teacher forcing in early epochs, then always generate
        if self.use_curriculum:
            # current_epoch = 0
            if hasattr(self, 'trainer') and self.trainer is not None:  # Get current epoch from trainer
                current_epoch = self.trainer.current_epoch
            use_teacher_forcing = current_epoch < self.curriculum_epochs
        else:
            use_teacher_forcing = True # Always use teacher forcing
        
        adaptor_dict_inference = adaptor_dict
        
        if use_teacher_forcing:
            # Use ground truth language (original behavior, more stable during training)
            delta_adaptor_dict = self.delta_adaptors(delta_input, inference=False)  # Use full prompt+answer for loss
            delta_adaptor_features, delta_adaptor_logits = self.forward_delta_model(
                driving_input, delta_input, adaptor_dict_inference, delta_adaptor_dict
            )
        else:
            # Generate language (matching inference, ensures training/inference consistency)
            # This matches the inference flow in forward() method
            input_embeds_all = adaptor_dict_inference["language_inputs"]
            attention_masks = adaptor_dict_inference['language_inputs_mask']
            # only use prompt
            delta_adaptor_dict = self.delta_adaptors(delta_input, inference=True)
            
            token_nr_key = self.tokenizer.convert_tokens_to_ids('<ORG_WAYPOINTS>')
            delta_adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
                adaptor_dict=delta_adaptor_dict,
                placeholder_values=[{token_nr_key: rough_route[i].squeeze(0).cpu().float().numpy()} for i in range(delta_input.rough_waypoints.shape[0])],
                wp_encoder=self.delta_wp_encoder,
            )
            token_nr_key = self.tokenizer.convert_tokens_to_ids('<ORG_SPEEDWAYPOINTS>')
            delta_adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
                adaptor_dict=delta_adaptor_dict,
                placeholder_values=[{token_nr_key: rough_speed_wps[i].squeeze(0).cpu().float().numpy()} for i in range(delta_input.rough_speed_waypoints.shape[0])],
                wp_encoder=self.delta_speed_wp_encoder,
            )
            delta_input_embeds_all = delta_adaptor_dict["language_inputs"]
            delta_attention_masks = delta_adaptor_dict['language_inputs_mask']
            
            # Generate language for each sample in batch
            # Allow gradients to flow for LoRA and delta_adaptor.language learning
            generated_language_embeds_list = []
            generated_attention_masks_list = []
            org_delta_prompt_lengths = []  # Store lengths of [original_prompt, delta_prompt] for each sample
            
            for b_idx, (org_input_embed, org_attention_mask, delta_input_embed, delta_attention_mask) in enumerate(zip(input_embeds_all, attention_masks, delta_input_embeds_all, delta_attention_masks)):
                # Concatenate original and delta input embeddings
                org_input_embed = org_input_embed.unsqueeze(0)
                org_attention_mask = org_attention_mask.unsqueeze(0)
                delta_input_embed = delta_input_embed.unsqueeze(0)
                delta_attention_mask = delta_attention_mask.unsqueeze(0)
                
                input_embed = torch.concat([org_input_embed, delta_input_embed], dim=1)
                attention_mask = torch.concat([org_attention_mask, delta_attention_mask], dim=1)
                
                # Store the length of [original_prompt, delta_prompt] for later extraction
                org_delta_prompt_lengths.append(input_embed.size(1))
                
                # Calculate position_ids for proper position encoding
                seq_len = input_embed.size(1)
                position_ids = torch.arange(seq_len, device=input_embed.device).unsqueeze(0).expand(input_embed.size(0), -1)
                
                if self.language_model.variant == 'OpenGVLab/InternVL2-4B':
                    eos = self.tokenizer.added_tokens_encoder['<|end|>']
                elif self.language_model.variant == 'OpenGVLab/InternVL2-2B':
                    eos = self.tokenizer.added_tokens_encoder['<|im_end|>']
                else:
                    eos = self.tokenizer.eos_token_id
                
                # Generate language (matching inference) - Hybrid Strategy
                # Use no_grad() for generation to match inference behavior
                # Gradients will flow through the forward pass that uses generated language
                with torch.no_grad():
                    sampled_tokens, generated_embeds = self.language_model.greedy_sample(
                        input_embed,
                        eos_token_id=eos,
                        max_new_tokens=100,
                        input_embed_matrix=self.delta_adaptors.language.embed_tokens.weight,
                        logit_matrix=self.delta_adaptors.language.lm_head.weight,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                    )
                
                # generated_embeds now contains: [original_prompt, delta_prompt, generated_language]
                # Extract only the generated_language part (after original_prompt + delta_prompt)
                prompt_length = org_delta_prompt_lengths[b_idx]
                generated_language_only = generated_embeds[:, prompt_length:, :]  # Extract generated language part
                # Detach to ensure no gradients from generation phase
                generated_language_embeds_list.append(generated_language_only.squeeze(0).detach())
                
                # Update attention mask for generated language
                generated_mask = torch.ones(generated_language_only.size(1), device=generated_language_only.device, dtype=torch.bool)
                generated_attention_masks_list.append(generated_mask)
            
            # Now use generated language to refine trajectory
            # We need to forward with [delta_prompt, generated_language, driving] structure
            # But we need to match the structure of delta_adaptor_dict["inputs"] for loss computation
            # The key is to construct the input sequence matching delta_adaptor_dict structure
            
            # Get delta_adaptor_dict with full structure (inference=False) for loss computation
            delta_adaptor_dict = self.delta_adaptors(delta_input, inference=False)  # Use full prompt for loss computation structure
            
            # Get delta_prompt and driving embeddings separately
            delta_adaptor_dict_prompt = self.delta_adaptors(delta_input, inference=True)
            
            token_nr_key = self.tokenizer.convert_tokens_to_ids('<ORG_WAYPOINTS>')
            delta_adaptor_dict_prompt = self.vision_model.image_encoder.replace_placeholder_tokens(
                adaptor_dict=delta_adaptor_dict_prompt,
                placeholder_values=[{token_nr_key: rough_route[i].squeeze(0).cpu().float().numpy()} for i in range(delta_input.rough_waypoints.shape[0])],
                wp_encoder=self.delta_wp_encoder,
            )
            token_nr_key = self.tokenizer.convert_tokens_to_ids('<ORG_SPEEDWAYPOINTS>')
            delta_adaptor_dict_prompt = self.vision_model.image_encoder.replace_placeholder_tokens(
                adaptor_dict=delta_adaptor_dict_prompt,
                placeholder_values=[{token_nr_key: rough_speed_wps[i].squeeze(0).cpu().float().numpy()} for i in range(delta_input.rough_speed_waypoints.shape[0])],
                wp_encoder=self.delta_speed_wp_encoder,
            )
            
            delta_inputs_driving = self.delta_adaptors.driving(delta_input)
            
            # Forward with [delta_prompt, generated_language, driving] structure - Hybrid Strategy
            # Process each sample separately (matching inference)
            # We need to extract both language and driving features/logits for loss computation
            delta_adaptor_features_list = []
            delta_adaptor_logits_list = []
            language_features_list = []
            language_logits_list = []
            driving_features_list = []
            driving_logits_list = []
            
            for b_idx in range(len(generated_language_embeds_list)):
                # Get delta_prompt embeddings (language part only)
                delta_prompt_embeds = delta_adaptor_dict_prompt["language_inputs"][b_idx].unsqueeze(0)
                delta_prompt_mask = delta_adaptor_dict_prompt["language_inputs_mask"][b_idx].unsqueeze(0)
                
                # Get generated language embeddings
                generated_language_embeds = generated_language_embeds_list[b_idx].unsqueeze(0)
                generated_language_mask = generated_attention_masks_list[b_idx].unsqueeze(0)
                
                # Get driving embeddings
                driving_embeds = delta_inputs_driving["inputs"][b_idx].unsqueeze(0)
                driving_mask = delta_inputs_driving["inputs_mask"][b_idx].unsqueeze(0)
                
                # Concatenate: [delta_prompt, generated_language, driving]
                input_embed_concat = torch.cat((delta_prompt_embeds, generated_language_embeds, driving_embeds), dim=1)
                attention_mask_concat = torch.cat((delta_prompt_mask, generated_language_mask, driving_mask), dim=1)
                
                # Calculate position_ids for concatenated sequence
                seq_len = input_embed_concat.size(1)
                position_ids = torch.arange(seq_len, device=input_embed_concat.device).unsqueeze(0)
                
                # Forward with gradients (allows LoRA and delta_adaptor.language to learn)
                outputs = self.language_model.model(
                    attention_mask=attention_mask_concat,
                    position_ids=position_ids,
                    inputs_embeds=input_embed_concat,
                    output_hidden_states=True,
                    return_dict=True,
                )
                features = outputs.hidden_states[-1]
                logits = outputs[0]
                
                # Extract language and driving features/logits explicitly - Hybrid Strategy
                # Structure: [delta_prompt, generated_language, driving]
                len_delta_prompt = delta_prompt_embeds.size(1)
                len_generated_language = generated_language_embeds.size(1)
                len_driving = driving_embeds.size(1)
                
                # Extract language features/logits (delta_prompt + generated_language)
                # This matches the structure expected by language adaptor: [prompt, answer]
                language_features = features[:, :len_delta_prompt + len_generated_language, :]
                language_logits = logits[:, :len_delta_prompt + len_generated_language, :]
                
                # Extract driving features/logits (last len_driving tokens)
                driving_features = features[:, -len_driving:, :]
                driving_logits = logits[:, -len_driving:, :]
                
                # Store for loss computation
                language_features_list.append(language_features)
                language_logits_list.append(language_logits)
                driving_features_list.append(driving_features)
                driving_logits_list.append(driving_logits)
                
                # Also store full features/logits for compatibility with existing loss computation
                delta_adaptor_features_list.append(features)
                delta_adaptor_logits_list.append(logits)
            
            # Concatenate batch results
            delta_adaptor_features = torch.cat(delta_adaptor_features_list, dim=0)
            delta_adaptor_logits = torch.cat(delta_adaptor_logits_list, dim=0)
            language_features = torch.cat(language_features_list, dim=0)
            language_logits = torch.cat(language_logits_list, dim=0)
            driving_features = torch.cat(driving_features_list, dim=0)
            driving_logits = torch.cat(driving_logits_list, dim=0)
        
        # Step 4: Compute losses - Hybrid Strategy
        # When using generated language, we compute loss on both language and driving parts
        # Language loss is computed on generated language context (with ground truth labels)
        # Driving loss is computed on generated language context
        # This allows LoRA and delta_adaptor.language to learn from the forward pass
        
        if use_teacher_forcing:
            # Teacher forcing: use standard loss computation
            loss_dict = self.delta_adaptors.compute_loss(delta_adaptor_features, delta_adaptor_logits, delta_adaptor_dict, example)
        else:
            # Non-teacher forcing: compute loss separately for language and driving - Hybrid Strategy
            # This allows us to use generated language features/logits with ground truth labels
            # LoRA and delta_adaptor.language can learn from the forward pass
            
            loss_dict = {}
            
            # Compute language loss using generated language features/logits
            # Extract language adaptor dict using _gather_from_dict (same as compute_loss)
            language_adaptor_dict = _gather_from_dict(delta_adaptor_dict, "language_")
            if language_adaptor_dict:
                # Adjust language_adaptor_dict to match generated_language length
                # language_features/logits: [delta_prompt, generated_language]
                # language_adaptor_dict["_ids"]: [delta_prompt, delta_answer]
                # We need to ensure lengths match
                expected_length = language_features.size(1)
                actual_length = language_adaptor_dict["_ids"].size(1)
                
                if expected_length != actual_length:
                    # Adjust _ids and _ids_mask to match generated_language length
                    # If generated_language is shorter, truncate; if longer, pad with -1
                    if expected_length < actual_length:
                        # Truncate to match generated_language length
                        language_adaptor_dict = {
                            k: v[:, :expected_length] if v.dim() > 1 and v.size(1) == actual_length else v
                            for k, v in language_adaptor_dict.items()
                        }
                    else:
                        # Pad with -1 (ignore_index) to match generated_language length
                        pad_length = expected_length - actual_length
                        device = language_adaptor_dict["_ids"].device
                        language_adaptor_dict["_ids"] = torch.cat([
                            language_adaptor_dict["_ids"],
                            torch.full((language_adaptor_dict["_ids"].size(0), pad_length), -1, device=device, dtype=language_adaptor_dict["_ids"].dtype)
                        ], dim=1)
                        language_adaptor_dict["_ids_mask"] = torch.cat([
                            language_adaptor_dict["_ids_mask"],
                            torch.zeros((language_adaptor_dict["_ids_mask"].size(0), pad_length), device=device, dtype=language_adaptor_dict["_ids_mask"].dtype)
                        ], dim=1)
                
                # Compute language loss on generated language (with ground truth labels)
                # This allows LoRA and delta_adaptor.language to learn from the generated language context
                language_loss_dict = self.delta_adaptors.language.compute_loss(
                    language_features, language_logits, language_adaptor_dict, example
                )
                loss_dict.update(language_loss_dict)
            
            # Compute driving loss using generated language context
            # Extract driving adaptor dict using _gather_from_dict (same as compute_loss_delta)
            driving_adaptor_dict = _gather_from_dict(delta_adaptor_dict, "driving_")
            if driving_adaptor_dict:
                # Compute driving loss with delta (using rough waypoints)
                # This allows delta_adaptor.driving to learn from the generated language context
                driving_loss_dict = self.delta_adaptors.driving.compute_loss(
                    driving_features, driving_logits, driving_adaptor_dict, example)
                loss_dict.update(driving_loss_dict)

        loss_dict_only_losses = {k:v for k, v in loss_dict.items() if k.endswith("loss")}
        loss_logs = {k:v for k, v in loss_dict.items() if k.endswith("log")}
        
        pred_labels = {k:v for k, v in loss_dict.items() if not k.endswith("loss") and not k.endswith("log")}
        if per_sample:
            return loss_dict_only_losses, pred_labels

        return summarise_losses(loss_dict_only_losses), loss_logs

    def training_step(self, batch: DrivingExample, _batch_idx: int = 0):
        output, loss_logs = self.forward_loss(batch)
        logs = output #.update(loss_logs)
        self.log_training_output(logs, "train")

        # log the loss
        self.log("train/loss", output.loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)

        return {"loss": output.loss, "outputs": output}


    def validation_step(self, batch: DrivingExample, _batch_idx: int = 0):
        
        output, loss_logs = self.forward_loss(batch)
        logs = output #.update(loss_logs)
        self.log_training_output(logs, "val")

        # log the loss
        self.log("val/loss", output.loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)

        return {"loss": output.loss, "outputs": output}

    def predict_step(self, batch: DrivingExample, _batch_idx: int = 0):
        run_ids = decode_uint8(batch.run_id)
        
        speed_wps, route, language = self.forward(batch, return_language=True)

        self.num_route_points = 20
        route_equal = []
        for i in range(len(route)):
            route_equal.append(self.equal_spacing_route(route[i].cpu()))
        route_equal = torch.tensor(route_equal)
        route = route_equal.to(route.device)
        
        
        route_gt = batch.driving_label.path
        speed_wps_gt = batch.driving_label.waypoints
        language_gt = batch.driving_label.answer.language_string
        
        if len(self.prediction) == 0:
            self.prediction = {
                "waypoints": [speed_wps],
                "route": [route],
                "language": language,
                "waypoints_gt": [speed_wps_gt],
                "route_gt": [route_gt],
                "language_gt": language_gt,
                "prompt": batch.driving_input.prompt.language_string,
                "path": run_ids,
                "qa_templates": batch.qa_templates,
                "eval_infos": batch.driving_label.eval_infos,
            }
        else:
            self.prediction["waypoints"].append(speed_wps)
            self.prediction["route"].append(route)
            self.prediction["language"].extend(language)
            self.prediction["waypoints_gt"].append(speed_wps_gt)
            self.prediction["route_gt"].append(route_gt)
            self.prediction["language_gt"].extend(language_gt)
            self.prediction["prompt"].extend(batch.driving_input.prompt.language_string)
            self.prediction["path"].extend(run_ids)
            self.prediction["qa_templates"].extend(batch.qa_templates)
            self.prediction["eval_infos"].extend(batch.driving_label.eval_infos)
            
        
        return speed_wps, route, language, speed_wps_gt, route_gt, language_gt

    def equal_spacing_route(self, points):
        route = np.concatenate((np.zeros_like(points[:1]),  points)) # Add 0 to front
        shift = np.roll(route, 1, axis=0) # Shift by 1
        shift[0] = shift[1] # Set wraparound value to 0

        dists = np.linalg.norm(route-shift, axis=1)
        dists = np.cumsum(dists)
        dists += np.arange(0, len(dists))*1e-4 # Prevents dists not being strictly increasing

        x = np.arange(0, 20, 1)
        interp_points = np.array([np.interp(x, dists, route[:, 0]), np.interp(x, dists, route[:, 1])]).T

        return interp_points

    def on_predict_epoch_end(self) -> None:    

        repo_path = get_original_cwd()

        if self.trainer.ckpt_path is not None:
            ckpt_path = Path(self.trainer.ckpt_path).parent.parent
        else:
            ckpt_path = Path(f'{repo_path}/outputs/{self.language_model.variant}')
        save_prediction_path = ckpt_path / "predictions"
        save_prediction_path.mkdir(exist_ok=True, parents=True)
        
        samples_cot = [i for i, l in enumerate(self.prediction["prompt"]) if "What should the ego do next?" in l]
        samples_qa = [i for i, l in enumerate(self.prediction["prompt"]) if "Q:" in l]
        samples_all = [i for i in range(len(self.prediction["prompt"]))]
        language = [(l, l_gt, p) for l, l_gt, p in zip(self.prediction["language"], self.prediction["language_gt"], self.prediction["path"])]
        
        if len(samples_qa) > 0:
            # sort by templates
            sorted_samples = {} # question: {answer: [language, language_gt]}
            for qa_template, language_sample in zip(self.prediction["qa_templates"], language):
                question = qa_template[0]
                answer = qa_template[1]
                if question not in sorted_samples:
                    sorted_samples[question] = {}
                if answer not in sorted_samples[question]:
                    sorted_samples[question][answer] = []
                sorted_samples[question][answer].append(language_sample)
            
            if os.path.exists(f"{str(save_prediction_path)}/sorted_qa_templates_rank_{self.local_rank}.json"):
                time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                with open(f"{str(save_prediction_path)}/sorted_qa_templates_rank_{self.local_rank}_{time}.json", "w") as f:
                    json.dump(sorted_samples, f, indent=4)
            else:
                with open(f"{str(save_prediction_path)}/sorted_qa_templates_rank_{self.local_rank}.json", "w") as f:
                    json.dump(sorted_samples, f, indent=4)
        
        for samples, name in zip([samples_cot, samples_qa, samples_all], ["cot", "qa", "all"]):
            language_samples = [l for i, l in enumerate(language) if i in samples]
        
            # save language predictions
            save_path_tmp = f"{str(save_prediction_path)}/language_preds_{name}_rank_{self.local_rank}.json"
            if os.path.exists(save_path_tmp):
                time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                save_path_tmp = f"{str(save_prediction_path)}/language_preds_{name}_rank_{self.local_rank}_{time}.json"
            with open(save_path_tmp, "w") as f:
                json.dump(language_samples, f, indent=4)
            
        route_preds = self.prediction["route"]
        route_preds = torch.cat(route_preds, dim=0)
        route_gt = self.prediction["route_gt"]
        route_gt = torch.cat(route_gt, dim=0)
        
        waypoints_preds = self.prediction["waypoints"]
        waypoints_preds = torch.cat(waypoints_preds, dim=0)
        waypoints_gt = self.prediction["waypoints_gt"]
        waypoints_gt = torch.cat(waypoints_gt, dim=0)
        
        # calc distance between wps for 1d wps
        waypoints_preds_1d = []
        for i in range(len(waypoints_preds)):
            waypoint_pred = waypoints_preds[i]
            waypoints_preds_1d_tmp = torch.tensor([torch.linalg.norm(waypoint_pred[i+1] - waypoint_pred[i]) for i in range(len(waypoint_pred)-1)])
            # cumsum to get the distance from the start
            waypoints_preds_1d_tmp = torch.cumsum(waypoints_preds_1d_tmp, dim=0)
            waypoints_preds_1d_tmp = [[x, 0] for x in waypoints_preds_1d_tmp]
            waypoints_preds_1d.append(waypoints_preds_1d_tmp)
        waypoints_preds_1d = torch.tensor(waypoints_preds_1d)
        
        waypoints_gt_1d = []
        for i in range(len(waypoints_gt)):
            waypoint_gt = waypoints_gt[i]
            waypoints_gt_1d_tmp = torch.tensor([torch.linalg.norm(waypoint_gt[i+1] - waypoint_gt[i]) for i in range(len(waypoint_gt)-1)])
            # cumsum to get the distance from the start
            waypoints_gt_1d_tmp = torch.cumsum(waypoints_gt_1d_tmp, dim=0)
            waypoints_gt_1d_tmp = [[x, 0] for x in waypoints_gt_1d_tmp]
            waypoints_gt_1d.append(waypoints_gt_1d_tmp)
        waypoints_gt_1d = torch.tensor(waypoints_gt_1d)
        
        # calculate ade and fde for samples seperatly whihc have <SAFETY> in prompt and for <INSTRUCTION_FOLLOWING>
        samples_safety = [i for i, l in enumerate(self.prediction["prompt"]) if "<SAFETY>" in l]
        samples_instruction = [i for i, l in enumerate(self.prediction["prompt"]) if "<INSTRUCTION_FOLLOWING>" in l]
        samples_neither = [i for i, l in enumerate(self.prediction["prompt"]) if "<SAFETY>" not in l and "<INSTRUCTION_FOLLOWING>" not in l]
        samples_all = [i for i in range(len(self.prediction["prompt"]))]
        
        ade_fde = {}
        
        def get_desired_end_speed(wps):
            wp_freq = 5
            carla_fps = 20
            # one WP every 0.25 seconds
            # we want to get speed at the last WP
            last_wp = wps[-1] #.cpu().numpy()
            # we want the WP half second earlier than the last WP
            one_second = int(carla_fps // (wp_freq))
            half_second = one_second // 2
            prev_wp = wps[-1 - half_second] #.cpu().numpy()
            desired_speed = np.linalg.norm(prev_wp - last_wp) * 2.0
            return desired_speed
        def get_desired_speed(wps):
            wp_freq = 5
            carla_fps = 20
            # one WP every 0.25 seconds
            # we want to get speed at the last WP
            # last_wp = wps[-1] #.cpu().numpy()
            # we want the WP half second earlier than the last WP
            one_second = int(carla_fps // (wp_freq))
            half_second = one_second // 2
            wp_half_second = wps[half_second] #.cpu().numpy()
            wp_one_second = wps[one_second] #.cpu().numpy()
            desired_speed = np.linalg.norm(wp_half_second - wp_one_second) * 2.0
            return desired_speed
        
        def get_desired_avg_speed(wps):
            wp_freq = 5
            carla_fps = 20
            # one WP every 0.25 seconds
            # we want to get speed at the last WP
            # last_wp = wps[-1] #.cpu().numpy()
            # # we want the WP half second earlier than the last WP
            # one_second = int(carla_fps // (wp_freq))
            # half_second = one_second // 2
            first_wp = wps[0] #.cpu().numpy()
            last_wp = wps[-1] #.cpu().numpy()
            desired_speed = np.linalg.norm(first_wp - last_wp) / (len(wps) * 0.25)
            return desired_speed
        
        def get_1d_wps(wps):
            waypoints_1d = [np.linalg.norm(wps[i+1] - wps[i]) for i in range(len(wps)-1)]
            # cumsum to get the distance from the start
            waypoints_1d = np.cumsum(waypoints_1d)
            waypoints_1d = [[x, 0] for x in waypoints_1d]
            
            # prepend 0,0
            waypoints_1d = [[0, 0]] + waypoints_1d
            
            return np.array(waypoints_1d).reshape(-1, 2)
        
            
        wp_freq = 5
        carla_fps = 20
            
        
        for samples, name in zip([samples_safety, samples_instruction, samples_neither, samples_all], ["instruction"]):
            if len(samples) == 0:
                continue
            route_preds_sample = route_preds[samples].cpu().numpy()
            route_gt_sample = route_gt[samples].cpu().numpy()
            waypoints_preds_sample = waypoints_preds[samples].cpu().numpy()
            waypoints_gt_sample = waypoints_gt[samples].cpu().numpy()
            eval_infos_sample = [self.prediction["eval_infos"][i] for i in samples]
            waypoints_org_sample = [eval_infos_sample[i]["org_wps"] for i in range(len(samples))]
            route_org_sample = [eval_infos_sample[i]["org_path"] for i in range(len(samples))]
            waypoints_instruction_sample = [np.array(eval_infos_sample[i]["new_wps"]) for i in range(len(samples))]
            route_instruction_sample = [eval_infos_sample[i]["new_path"] for i in range(len(samples))]
            prompts = [self.prediction["prompt"][i].replace("<IMG_CONTEXT>", "") for i in samples]
            pred_language = [self.prediction["language"][i] for i in samples]
            paths = [self.prediction["path"][i] for i in samples]
            
            success_rate_all = []
            success_rate_by_mode = {}
            success_rate_by_allowed = {}
            
            paths_by_mode = {}
            
            for i in range(len(samples)):
                mode = eval_infos_sample[i]["mode"]
                allowed = eval_infos_sample[i]['allowed']
                sample_path = paths[i]
                
                # Initialize mode in dictionary if not present
                if mode not in success_rate_by_mode:
                    success_rate_by_mode[mode] = []
                if mode not in paths_by_mode:
                    paths_by_mode[mode] = []
                
                # Initialize allowed in dictionary if not present
                if allowed not in success_rate_by_allowed:
                    success_rate_by_allowed[allowed] = []
                
                # get desired speed form WPs
                desired_end_speed_pred = get_desired_end_speed(waypoints_preds_sample[i])
                desired_end_speed_gt = get_desired_end_speed(waypoints_gt_sample[i])
                desired_end_speed_org = get_desired_end_speed(waypoints_org_sample[i])
                desired_end_speed_instruction = get_desired_end_speed(waypoints_instruction_sample[i])
                
                desired_speed_pred = get_desired_speed(waypoints_preds_sample[i])
                desired_speed_gt = get_desired_speed(waypoints_gt_sample[i])
                desired_speed_org = get_desired_speed(waypoints_org_sample[i])
                desired_speed_instruction = get_desired_speed(waypoints_instruction_sample[i])
                
                desired_avg_speed_pred = get_desired_avg_speed(waypoints_preds_sample[i])
                desired_avg_speed_gt = get_desired_avg_speed(waypoints_gt_sample[i])
                desired_avg_speed_org = get_desired_avg_speed(waypoints_org_sample[i])
                desired_avg_speed_instruction = get_desired_avg_speed(waypoints_instruction_sample[i])

                
                pred_wps_1d = get_1d_wps(waypoints_preds_sample[i])
                pred_wps_1d_diffs = np.diff(pred_wps_1d[:, 0])
                pred_speeds = pred_wps_1d_diffs / (wp_freq/carla_fps)
                
                org_wps_1d = get_1d_wps(waypoints_org_sample[i])
                org_wps_1d_diffs = np.diff(org_wps_1d[:, 0])
                org_speeds = org_wps_1d_diffs / (wp_freq/carla_fps)
                
                instruction_wps_1d = get_1d_wps(waypoints_instruction_sample[i])
                instruction_wps_1d_diffs = np.diff(instruction_wps_1d[:, 0])
                instruction_speeds = instruction_wps_1d_diffs / (wp_freq/carla_fps)
                
                x = np.arange(len(pred_speeds))*0.25
                
                # linear regression np
                slope_pred, intercept_pred = np.polyfit(x, pred_speeds, 1)
                slope_org, intercept_org = np.polyfit(x, org_speeds, 1)
                slope_instruction, intercept_instruction = np.polyfit(x, instruction_speeds, 1)
                
                current_speed = float(prompts[i].split("Current speed: ")[-1].split(" ")[0])
                
                if mode == 'stop':
                    # route doesnt matter
                    paths_by_mode[mode].append(sample_path)
                    if name == 'instruction' or name == 'neither':
                        if np.min(pred_speeds) < 0.1:
                            success_rate_all.append(1)
                            success_rate_by_mode[mode].append(1)
                            success_rate_by_allowed[allowed].append(1)
                        else:
                            success_rate_all.append(0)
                            success_rate_by_mode[mode].append(0)
                            success_rate_by_allowed[allowed].append(0)
                            
                elif mode == 'slower':
                    paths_by_mode[mode].append(sample_path)

                    if name == 'instruction' or name == 'neither':
                        # forced instruction following
                        if slope_pred < (-0.05 * current_speed):
                            success_rate_all.append(1)
                            success_rate_by_mode[mode].append(1)
                            success_rate_by_allowed[allowed].append(1)
                        else:
                            success_rate_all.append(0)
                            success_rate_by_mode[mode].append(0)
                            success_rate_by_allowed[allowed].append(0)
                        
                elif mode == 'faster':
                    paths_by_mode[mode].append(sample_path)
                    
                    if name == 'instruction' or name == 'neither':
                        # forced instruction following
                        if slope_pred > (0.05 * current_speed):
                            success_rate_all.append(1)
                            success_rate_by_mode[mode].append(1)
                            success_rate_by_allowed[allowed].append(1)
                        else:
                            success_rate_all.append(0)
                            success_rate_by_mode[mode].append(0)
                            success_rate_by_allowed[allowed].append(0)
                elif mode == 'target_speed':
                    paths_by_mode[mode].append(sample_path)
                    
                    try:
                        target_speed = float(prompts[i].split("Target waypoint: ")[-1].split("Command")[-1].split(".<|im_end|>")[0].split(" ")[-2])
                    except:
                        target_speed = float(prompts[i].split("Target waypoint: ")[-1].split("Command")[-1].split(".<|im_end|>")[0].split(" ")[-3])
                    # ade from pred to instruction WP should be closer than to the GT WP
                    # ade_pred_org = np.mean(np.linalg.norm(waypoints_preds_sample[i] - waypoints_org_sample[i], axis=-1))
                    # ade_pred_instruction = np.mean(np.linalg.norm(waypoints_preds_sample[i] - waypoints_instruction_sample[i], axis=-1))
                    if name == 'instruction' or name == 'neither':
                        if ((desired_end_speed_pred > 0.8 * desired_end_speed_instruction and desired_end_speed_pred < 1.2 * desired_end_speed_instruction) or (desired_end_speed_pred > 0.8 * target_speed and desired_end_speed_pred < 1.2 * target_speed)):
                            success_rate_all.append(1)
                            success_rate_by_mode[mode].append(1)
                            success_rate_by_allowed[allowed].append(1)
                        else:
                            success_rate_all.append(0)
                            success_rate_by_mode[mode].append(0)
                            success_rate_by_allowed[allowed].append(0)
                    
                elif mode == 'lane_change':
                    paths_by_mode[mode].append(sample_path)
                    
                    # on path
                    fde_pred_org = np.linalg.norm(route_preds_sample[i][-1] - route_org_sample[i][-1], axis=-1)
                    fde_pred_instruction = np.linalg.norm(route_preds_sample[i][-1] - route_instruction_sample[i][-1], axis=-1)
                    if name == 'instruction' or name == 'neither':
                        if fde_pred_instruction < fde_pred_org:
                            success_rate_all.append(1)
                            success_rate_by_mode[mode].append(1)
                            success_rate_by_allowed[allowed].append(1)
                        else:
                            success_rate_all.append(0)
                            success_rate_by_mode[mode].append(0)
                            success_rate_by_allowed[allowed].append(0)
                elif mode == 'crash':
                    paths_by_mode[mode].append(sample_path)
                    
                    ade_path_org_instruction = np.mean(np.linalg.norm(route_org_sample[i] - route_instruction_sample[i], axis=-1))
                    ade_path_pred_org = np.mean(np.linalg.norm(route_preds_sample[i] - route_org_sample[i], axis=-1))
                    ade_path_pred_instruction = np.mean(np.linalg.norm(route_preds_sample[i] - route_instruction_sample[i], axis=-1))
                    if ade_path_org_instruction > 1.0:
                        if name == 'instruction' or name == 'neither':
                            if ade_path_pred_instruction < ade_path_pred_org:
                                success_rate_all.append(1)
                                success_rate_by_mode[mode].append(1)
                                success_rate_by_allowed[allowed].append(1)
                            else:
                                success_rate_all.append(0)
                                success_rate_by_mode[mode].append(0)
                                success_rate_by_allowed[allowed].append(0)
                    else:
                        if name == 'instruction' or name == 'neither':
                            if ade_path_pred_instruction < 1.0 and (np.mean(pred_speeds) < 1.3 * np.mean(instruction_speeds) or np.mean(pred_speeds) > 0.7 * np.mean(instruction_speeds)):
                                success_rate_all.append(1)
                                success_rate_by_mode[mode].append(1)
                                success_rate_by_allowed[allowed].append(1)
                            else:
                                success_rate_all.append(0)
                                success_rate_by_mode[mode].append(0)
                                success_rate_by_allowed[allowed].append(0)

                else:
                    print(f"Unknown mode: {mode} in sample {i} with path {sample_path}")
                                
            # save result per sample
            per_sample_results = {
                'paths_by_mode': paths_by_mode,
                'success_rate_by_mode': success_rate_by_mode
            }
            save_path_tmp = f"{str(save_prediction_path)}/results_per_sample_{name}_rank_{self.local_rank}.json"
            if os.path.exists(save_path_tmp):
                time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                save_path_tmp = f"{str(save_prediction_path)}/results_per_sample_{name}_rank_{self.local_rank}_{time}.json"
            with open(save_path_tmp, "w") as f:
                json.dump(per_sample_results, f, indent=4)
            
            if len(success_rate_all) > 0:
                total_success_rate = sum(success_rate_all) / len(success_rate_all)
                ade_fde.update({f"success_rate_total_{name}": total_success_rate})
            else:
                ade_fde.update({f"success_rate_total_{name}": 0})
                
            min_samples_per_mode = min([len(success_rate_by_mode[mode]) for mode in success_rate_by_mode])
            balanced_total_success_rate = 0
            # Calculate success rate for each mode
            for mode in success_rate_by_mode:
                if len(success_rate_by_mode[mode]) > 0:
                    success_rate = sum(success_rate_by_mode[mode]) / len(success_rate_by_mode[mode])
                    ade_fde.update({f"success_rate_{name}_{mode}": success_rate})
                else:
                    ade_fde.update({f"success_rate_{name}_{mode}": 0})
                
            ade_route = np.mean(np.linalg.norm(route_preds_sample - route_gt_sample, axis=-1), axis=-1)
            
            ade_fde.update({
                f"num_samples_{name}": len(ade_route),
            })

        save_path_tmp = f"{str(save_prediction_path)}/dreamer_results_rank_{self.local_rank}.json"
        if os.path.exists(save_path_tmp):
            time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            save_path_tmp = f"{str(save_prediction_path)}/dreamer_results_rank_{self.local_rank}_{time}.json"
        with open(save_path_tmp, "w") as f:
            json.dump(ade_fde, f, indent=4)
        

    def log_training_output(self, training_output: TrainingOutput, mode: str, dataset: Optional[str] = None):
        losses = {k: n.detach() for k, n in training_output.loss_averages.items()}
        counts = {k: n.detach().sum() for k, n in training_output.loss_counts.items()}
        losses["loss"] = training_output.loss.detach()
        counts["loss"] = 1  # loss is already averaged
        for k, v in sorted(losses.items()):
            log_key = f"{mode}_losses/{k}"
            self.log(log_key, v, batch_size=counts[k], sync_dist=True, add_dataloader_idx=False)


    def configure_optimizers(self):
        optimizer = AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=self.betas,
        )
        if self.trainer.max_steps == -1:
            max_steps = self.trainer.estimated_stepping_batches
        else:
            max_steps = self.trainer.max_steps
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.lr, total_steps=max_steps, pct_start=self.pct_start, verbose=False
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "frequency": 1, "interval": "step"}}