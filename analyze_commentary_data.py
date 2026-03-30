#!/usr/bin/env python3
"""
Script to analyze the commentary data generated from carla_commentary_generator
"""

import os
import json
import gzip
import glob
from collections import defaultdict, Counter
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

class CommentaryDataAnalyzer:
    def __init__(self, data_dir):
        """
        Initialize the analyzer with the data directory
        
        Args:
            data_dir: Path to the commentary data directory
        """
        self.data_dir = data_dir
        self.commentary_files = []
        self.stats = {
            'total_samples': 0,
            'scenarios': Counter(),
            'visible_objects': 0,
            'invisible_objects': 0,
            'object_classes': Counter(),
            'commentary_lengths': [],
            'templates': Counter(),
            'towns': Counter(),
            'routes': Counter(),
        }
        
    def load_data(self):
        """Load all commentary files from the data directory"""
        print(f"Loading commentary files from {self.data_dir}...")
        pattern = os.path.join(self.data_dir, '**/commentary/*.json.gz')
        self.commentary_files = glob.glob(pattern, recursive=True)
        print(f"Found {len(self.commentary_files)} commentary files")
        return self.commentary_files
    
    def analyze_single_file(self, file_path):
        """Analyze a single commentary file"""
        try:
            with gzip.open(file_path, 'rb') as f:
                data = json.loads(f.read().decode('utf-8'))
            
            # Update stats
            self.stats['total_samples'] += 1
            
            # Scenario
            scenario = data.get('scenario_name', 'Unknown')
            self.stats['scenarios'][scenario] += 1
            
            # Visible objects
            if data.get('cause_object_visible_in_image', False):
                self.stats['visible_objects'] += 1
            else:
                self.stats['invisible_objects'] += 1
            
            # Object class
            if data.get('cause_object'):
                obj_class = data['cause_object'].get('class', 'Unknown')
                self.stats['object_classes'][obj_class] += 1
            
            # Commentary length
            commentary = data.get('commentary', '')
            self.stats['commentary_lengths'].append(len(commentary))
            
            # Template
            template = data.get('commentary_template', '')
            self.stats['templates'][template] += 1
            
            # Extract town and route info from path
            path_parts = file_path.split('/')
            for part in path_parts:
                if part.startswith('Town'):
                    town = part.split('_')[0]
                    self.stats['towns'][town] += 1
                    break
            
            return data
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return None
    
    def analyze_all(self):
        """Analyze all commentary files"""
        print("\nAnalyzing commentary data...")
        for file_path in tqdm(self.commentary_files):
            self.analyze_single_file(file_path)
    
    def print_summary(self):
        """Print analysis summary"""
        print("\n" + "="*80)
        print("COMMENTARY DATA ANALYSIS SUMMARY")
        print("="*80)
        
        print(f"\n📊 Total Samples: {self.stats['total_samples']}")
        
        print(f"\n🎬 Scenarios (Top 10):")
        for scenario, count in self.stats['scenarios'].most_common(10):
            percentage = (count / self.stats['total_samples']) * 100
            scenario_str = str(scenario) if scenario is not None else 'None'
            print(f"  {scenario_str:40s}: {count:5d} ({percentage:5.2f}%)")
        
        print(f"\n👁️  Object Visibility:")
        total = self.stats['visible_objects'] + self.stats['invisible_objects']
        if total > 0:
            vis_pct = (self.stats['visible_objects'] / total) * 100
            invis_pct = (self.stats['invisible_objects'] / total) * 100
            print(f"  Visible objects:   {self.stats['visible_objects']:5d} ({vis_pct:5.2f}%)")
            print(f"  Invisible objects: {self.stats['invisible_objects']:5d} ({invis_pct:5.2f}%)")
        
        print(f"\n🚗 Object Classes:")
        for obj_class, count in self.stats['object_classes'].most_common():
            percentage = (count / sum(self.stats['object_classes'].values())) * 100
            print(f"  {obj_class:20s}: {count:5d} ({percentage:5.2f}%)")
        
        print(f"\n📝 Commentary Statistics:")
        if self.stats['commentary_lengths']:
            lengths = self.stats['commentary_lengths']
            print(f"  Min length:  {min(lengths):4d} characters")
            print(f"  Max length:  {max(lengths):4d} characters")
            print(f"  Mean length: {np.mean(lengths):6.2f} characters")
            print(f"  Median:      {np.median(lengths):6.2f} characters")
        
        print(f"\n📋 Templates (Top 10):")
        for i, (template, count) in enumerate(self.stats['templates'].most_common(10), 1):
            percentage = (count / self.stats['total_samples']) * 100
            # Truncate long templates
            template_short = (template[:70] + '...') if len(template) > 70 else template
            print(f"  {i:2d}. ({count:4d}, {percentage:5.2f}%) {template_short}")
        
        print(f"\n🏙️  Towns:")
        for town, count in sorted(self.stats['towns'].items()):
            percentage = (count / self.stats['total_samples']) * 100
            print(f"  {town:10s}: {count:5d} ({percentage:5.2f}%)")
        
        print(f"\n📊 Unique Templates: {len(self.stats['templates'])}")
        print("="*80)
    
    def save_stats(self, output_file):
        """Save statistics to a JSON file"""
        stats_to_save = {
            'total_samples': self.stats['total_samples'],
            'scenarios': dict(self.stats['scenarios']),
            'visible_objects': self.stats['visible_objects'],
            'invisible_objects': self.stats['invisible_objects'],
            'object_classes': dict(self.stats['object_classes']),
            'commentary_length_stats': {
                'min': int(min(self.stats['commentary_lengths'])) if self.stats['commentary_lengths'] else 0,
                'max': int(max(self.stats['commentary_lengths'])) if self.stats['commentary_lengths'] else 0,
                'mean': float(np.mean(self.stats['commentary_lengths'])) if self.stats['commentary_lengths'] else 0,
                'median': float(np.median(self.stats['commentary_lengths'])) if self.stats['commentary_lengths'] else 0,
            },
            'num_unique_templates': len(self.stats['templates']),
            'top_10_templates': [
                {'template': t, 'count': c, 'percentage': (c / self.stats['total_samples']) * 100}
                for t, c in self.stats['templates'].most_common(10)
            ],
            'towns': dict(self.stats['towns']),
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(stats_to_save, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Statistics saved to: {output_file}")
    
    def plot_distributions(self, output_dir):
        """Generate visualization plots"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Plot 1: Scenario distribution
        if self.stats['scenarios']:
            plt.figure(figsize=(12, 6))
            scenarios = self.stats['scenarios'].most_common(15)
            names = [s[0] if s[0] else 'None' for s in scenarios]
            counts = [s[1] for s in scenarios]
            plt.barh(names, counts)
            plt.xlabel('Count')
            plt.title('Top 15 Scenarios Distribution')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'scenarios_distribution.png'), dpi=150)
            plt.close()
            print(f"📈 Saved: scenarios_distribution.png")
        
        # Plot 2: Commentary length distribution
        if self.stats['commentary_lengths']:
            plt.figure(figsize=(10, 6))
            plt.hist(self.stats['commentary_lengths'], bins=50, edgecolor='black')
            plt.xlabel('Commentary Length (characters)')
            plt.ylabel('Frequency')
            plt.title('Commentary Length Distribution')
            plt.axvline(np.mean(self.stats['commentary_lengths']), color='r', 
                       linestyle='--', label=f"Mean: {np.mean(self.stats['commentary_lengths']):.1f}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'commentary_length_distribution.png'), dpi=150)
            plt.close()
            print(f"📈 Saved: commentary_length_distribution.png")
        
        # Plot 3: Object visibility
        if self.stats['visible_objects'] + self.stats['invisible_objects'] > 0:
            plt.figure(figsize=(8, 6))
            labels = ['Visible', 'Invisible']
            sizes = [self.stats['visible_objects'], self.stats['invisible_objects']]
            colors = ['#4CAF50', '#FFC107']
            plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            plt.title('Object Visibility Distribution')
            plt.axis('equal')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'object_visibility.png'), dpi=150)
            plt.close()
            print(f"📈 Saved: object_visibility.png")
        
        # Plot 4: Object classes
        if self.stats['object_classes']:
            plt.figure(figsize=(10, 6))
            classes = self.stats['object_classes'].most_common()
            names = [c[0] for c in classes]
            counts = [c[1] for c in classes]
            plt.barh(names, counts)
            plt.xlabel('Count')
            plt.title('Object Classes Distribution')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'object_classes.png'), dpi=150)
            plt.close()
            print(f"📈 Saved: object_classes.png")
        
        print(f"\n📁 All plots saved to: {output_dir}")
    
    def sample_examples(self, n=5):
        """Print sample commentary examples"""
        print("\n" + "="*80)
        print(f"SAMPLE EXAMPLES (Random {n})")
        print("="*80)
        
        import random
        sample_files = random.sample(self.commentary_files, min(n, len(self.commentary_files)))
        
        for i, file_path in enumerate(sample_files, 1):
            try:
                with gzip.open(file_path, 'rb') as f:
                    data = json.loads(f.read().decode('utf-8'))
                
                print(f"\n--- Example {i} ---")
                print(f"File: {Path(file_path).name}")
                print(f"Scenario: {data.get('scenario_name', 'Unknown')}")
                print(f"Commentary: {data.get('commentary', 'N/A')}")
                if data.get('cause_object'):
                    print(f"Cause Object: {data['cause_object'].get('class', 'Unknown')}")
                    print(f"Object Visible: {data.get('cause_object_visible_in_image', False)}")
            except Exception as e:
                print(f"Error loading example: {e}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze commentary data')
    parser.add_argument('--data-dir', type=str, 
                       default='/data/workspace/UHQ4SGH/simlingo/commentary/data_commentary/data',
                       help='Path to commentary data directory')
    parser.add_argument('--output-dir', type=str,
                       default='./analysis_results',
                       help='Output directory for analysis results')
    parser.add_argument('--save-stats', action='store_true',
                       help='Save statistics to JSON file')
    parser.add_argument('--plot', action='store_true',
                       help='Generate visualization plots')
    parser.add_argument('--samples', type=int, default=5,
                       help='Number of sample examples to show')
    
    args = parser.parse_args()
    
    # Create analyzer
    analyzer = CommentaryDataAnalyzer(args.data_dir)
    
    # Load and analyze data
    analyzer.load_data()
    analyzer.analyze_all()
    
    # Print summary
    analyzer.print_summary()
    
    # Show sample examples
    analyzer.sample_examples(n=args.samples)
    
    # Save stats if requested
    if args.save_stats:
        os.makedirs(args.output_dir, exist_ok=True)
        stats_file = os.path.join(args.output_dir, 'commentary_stats.json')
        analyzer.save_stats(stats_file)
    
    # Generate plots if requested
    if args.plot:
        plot_dir = os.path.join(args.output_dir, 'plots')
        analyzer.plot_distributions(plot_dir)


if __name__ == '__main__':
    main()
