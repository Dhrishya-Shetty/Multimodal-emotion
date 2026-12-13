# generate_flowchart.py
import os
from graphviz import Digraph

def create_project_flowchart():
    """Create a visual flowchart using Graphviz"""
    
    dot = Digraph(comment='Multimodal Emotion Recognition Project', 
                  format='png', 
                  graph_attr={'rankdir': 'LR', 'splines': 'ortho'},
                  node_attr={'shape': 'box', 'style': 'rounded'})
    
    # Main project node
    dot.node('project', 'Multimodal Emotion\nRecognition', 
             shape='cylinder', style='filled', fillcolor='lightblue')
    
    # Data module
    dot.node('data', '📊 Data Module', shape='folder', fillcolor='lightyellow', style='filled')
    dot.edge('project', 'data')
    
    dot.node('datasets', 'Datasets:\n- RAVDESS\n- TESS\n- CREMA-D', 
             shape='note', fillcolor='lightgreen', style='filled')
    dot.edge('data', 'datasets')
    
    dot.node('preprocess', 'Preprocessing:\n- Audio loading\n- MFCC extraction\n- Normalization', 
             shape='component', fillcolor='lightcoral', style='filled')
    dot.edge('data', 'preprocess')
    
    # Model module
    dot.node('model', '🤖 Model Module', shape='folder', fillcolor='lightyellow', style='filled')
    dot.edge('project', 'model')
    
    dot.node('emotionnet', 'EmotionNet:\n- 1D CNN layers\n- Batch normalization\n- Dropout\n- Fully connected', 
             shape='component', fillcolor='lightgreen', style='filled')
    dot.edge('model', 'emotionnet')
    
    # Training module
    dot.node('training', '🚀 Training Module', shape='folder', fillcolor='lightyellow', style='filled')
    dot.edge('project', 'training')
    
    dot.node('train_script', 'Training Scripts:\n- run_tess_combined.py\n- run_ravdess_proper.py\n- run_improved_training.py', 
             shape='note', fillcolor='lightblue', style='filled')
    dot.edge('training', 'train_script')
    
    dot.node('optimization', 'Optimization:\n- Adam optimizer\n- Learning rate scheduling\n- Early stopping', 
             shape='component', fillcolor='lightcoral', style='filled')
    dot.edge('training', 'optimization')
    
    # Evaluation module
    dot.node('eval', '📈 Evaluation Module', shape='folder', fillcolor='lightyellow', style='filled')
    dot.edge('project', 'eval')
    
    dot.node('metrics', 'Metrics:\n- Accuracy\n- Loss curves\n- Confusion matrix', 
             shape='component', fillcolor='lightgreen', style='filled')
    dot.edge('eval', 'metrics')
    
    dot.node('results', 'Results Storage:\n- Model checkpoints\n- JSON results\n- Plots', 
             shape='note', fillcolor='lightblue', style='filled')
    dot.edge('eval', 'results')
    
    # Workflow
    with dot.subgraph(name='cluster_workflow') as wf:
        wf.attr(label='Workflow', style='filled', fillcolor='lightgrey', fontsize='16')
        wf.node('w1', '1. Data Loading\n& Preprocessing')
        wf.node('w2', '2. Model\nInitialization')
        wf.node('w3', '3. Training\n& Validation')
        wf.node('w4', '4. Testing\n& Evaluation')
        wf.node('w5', '5. Results\nAnalysis')
        
        wf.edge('w1', 'w2')
        wf.edge('w2', 'w3')
        wf.edge('w3', 'w4')
        wf.edge('w4', 'w5')
    
    # Save and render
    dot.render('project_flowchart', view=True)
    print("✅ Flowchart saved as project_flowchart.png")

if __name__ == "__main__":
    try:
        from graphviz import Digraph
        create_project_flowchart()
    except ImportError:
        print("⚠ Graphviz not installed. Installing...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'graphviz'])
        try:
            from graphviz import Digraph
            create_project_flowchart()
        except:
            print("❌ Could not generate visual flowchart.")
            print("📋 Run the first script instead for text-based diagrams.")