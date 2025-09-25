# Dermoscopic GPT Evolution

A comprehensive dermoscopic image classification system that leverages multiple state-of-the-art AI models to classify skin lesions as either "Melanoma" or "Benign". This project extends and builds upon the foundational work by [Jinge Wang](https://github.com/JingeW/Dermoscopic-Image-ICL-GPT4), implementing advanced multi-model evaluation across multiple OpenAI GPT variants, with additional code for testing alternative models.

## 🚀 Research Background

This project is an **extended version** of the work on dermoscopic image classification using GPT-4V with in-context learning (ICL). The original research by [Jinge Wang](https://github.com/JingeW/Dermoscopic-Image-ICL-GPT4) demonstrated that few-shot learning could boost GPT-4V classification accuracy from around 50% to 75% using just 2-3 examples.

### 📄 Associated Research Paper

**"Evolving performance of GPT models in dermoscopic diagnosis. Comment on 'comparative assessment of GPT-4 vision in dermoscopic image analysis'"**

- **Authors**: Halima Akhter, Mohammad Iqbal Nouyed, Donald A. Adjeroh, Gangqing Hu
- **Status**: Under review
- **Key Findings**:
  - Newer GPT models (GPT-4.1, GPT-5, o3) show marked improvement over earlier versions
  - Advanced prompting strategies enhance accuracy to 75-80%
  - Version-aware evaluation is crucial for fair assessment of AI diagnostic capabilities

## 🔬 Technical Implementation & Extensions

### Workflow Based on Original Implementation
This project follows the exact workflow established by Jinge Wang's original research:

- **Data Selection**: Uses Jinge's data selection methodology and the same ISIC dataset
- **Data Preprocessing**: Implements Jinge's data resizing and labeling pipeline
- **Core Workflow**: Maintains the same preprocessing steps and data structure

### 🚀 Major Extensions & Modifications

#### 1. **Expanded Model Evaluation**
- **Original**: GPT-4 Turbo only
- **This Work**: 9 different OpenAI model variants (GPT-4 Turbo, GPT-4o, o3, GPT-4.1, GPT-5, etc.)
- **Additional Code**: Implementation for testing alternative models (Google Gemini, Mistral AI)

#### 2. **Modified API Calling Scripts**
- **Rewrote** Jinge's API calling code to support multiple OpenAI models
- **Enhanced** error handling and retry mechanisms for OpenAI API calls
- **Added** model-specific parameter optimization for different GPT variants
- **Additional Implementation**: API interfaces for alternative models (Gemini, Mistral)

#### 3. **Advanced Statistical Analysis**
- **Original**: Basic accuracy reporting
- **Added**: Statistical significance testing (t-tests)
- **Enhanced**: Comprehensive performance metrics analysis
- **Improved**: Cross-model comparison methodology

#### 4. **Custom Visualization & Analysis**
- **Replaced** original result visualization with custom plotting code
- **Created** new visualization types: line plots, heatmaps
- **Developed** comparative analysis across model evolution
- **Added** statistical significance visualization

### Novel Contributions
- **Multi-model GPT evaluation**: Comprehensive comparison across multiple OpenAI GPT iterations
- **Model evolution tracking**: Systematic evaluation of how newer GPT model versions improve performance
- **Statistical rigor**: T-test analysis for significance testing between model performances
- **Custom analytics**: Purpose-built visualization and analysis pipeline for multi-model comparison
- **Extended implementation**: Additional code for testing alternative AI models beyond OpenAI

## Overview

This project provides API calling scripts for dermoscopic image classification:
- **Primary Focus**: Multiple OpenAI GPT model variants (GPT-4, GPT-4.1, GPT-5, and O-series models)
- **Additional Implementation**: Code for testing alternative models such as Google Gemini and Mistral AI

## Features

- **Multiple Learning Paradigms**:
  - Zero-shot classification
  - Few-shot learning with exemplar images
  - KNN-based exemplar selection

- **Robust Processing**:
  - Automatic retry mechanisms
  - JSON-enforced responses
  - Batch processing with CSV output
  - Error handling and debugging

- **Flexible Configuration**:
  - Configurable model parameters
  - Multiple prompt versions
  - Image preprocessing options
  - Replication support for experiments

## Installation

1. Clone the repository:
```bash
git clone https://github.com/your-username/Dermoscopic-GPT-Evolution.git
cd Dermoscopic-GPT-Evolution
```

2. Install required dependencies:
```bash
pip install openai google-generativeai mistralai pandas pillow argparse
```

## API Setup

### OpenAI API
1. Get your API key from [OpenAI Platform](https://platform.openai.com/)
2. Replace `YOUR_OPENAI_API_KEY` in `API_calling_v_0.1_gpt_5.py`

### Google Gemini API
1. Get your API key from [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Replace `YOUR_GOOGLE_GEMINI_API_KEY` in `API_calling_v_0.1_gemini.py`

### Mistral API
1. Get your API key from [Mistral AI Platform](https://console.mistral.ai/)
2. Replace `YOUR_MISTRAL_API_KEY` in `API_calling_v_0.1_mistral.py`

## Usage

### OpenAI GPT Models (Primary Implementation)
```bash
python API_calling_v_0.1_gpt_5.py \
    --model gpt-4-turbo \
    --k 1 \
    --max_tokens 300 \
    --temperature 0 \
    --batch 10 \
    --rep 1 \
    --prompt_version v3.0 \
    --directory result_openai
```

### Alternative Models (Additional Code for Testing)

#### Google Gemini
```bash
python API_calling_v_0.1_gemini.py \
    --model gemini-1.5-pro \
    --k 1 \
    --max_tokens 4000 \
    --temperature 0.0 \
    --batch 10 \
    --rep 1 \
    --prompt_version v2.3 \
    --directory result_gemini
```

#### Mistral AI
```bash
python API_calling_v_0.1_mistral.py \
    --model mistral-small-latest \
    --k 1 \
    --max_tokens 300 \
    --temperature 0.0 \
    --batch 10 \
    --rep 1 \
    --prompt_version v3.0 \
    --directory result_mistral
```

## Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model` | Model name to use | varies by API |
| `--k` | Number of few-shot examples (0 for zero-shot) | 1 |
| `--max_tokens` | Maximum output tokens | 300 |
| `--temperature` | Sampling temperature | 0.0 |
| `--batch` | Batch size for CSV saving | 10 |
| `--knn` | Use KNN for exemplar selection | False |
| `--rep` | Replication ID | 1 |
| `--process` | Image preprocessing options | None |
| `--prompt_version` | Prompt version to use | v3.0 |
| `--directory` | Output directory | varies by API |

## Data Structure

Expected directory structure:
```
project/
├── data/
│   ├── all_resized/           # Query images
│   ├── bn_resized_label/      # Benign exemplars
│   ├── mm_resized_label/      # Melanoma exemplars
│   ├── bn_similarity_matrix_vit_resized.json
│   └── mm_similarity_matrix_vit_resized.json
├── API_calling_v_0.1_gpt_5.py
├── API_calling_v_0.1_gemini.py
├── API_calling_v_0.1_mistral.py
└── README.md
```

## Output

Each script generates:
- **JSON files**: Individual classification results with reasoning
- **CSV file**: Batch results with image names, classifications, and metrics
- **Error logs**: Text files for debugging failed classifications

Example JSON output:
```json
{
    "thoughts": "The image shows irregular borders and asymmetry consistent with melanoma characteristics.",
    "answer": "Melanoma"
}
```

## Analysis Scripts

### Custom Analysis Pipeline
- `analyzye_results.py`: Enhanced results analysis with statistical testing
- `result_analysis_devs.py`: Development analysis tools with t-test implementation
- `run_all_models.py`: Batch execution across multiple AI providers
- `to_generate_plots/`: Custom visualization code for line plots and heatmaps

### Key Analysis Features
- **Statistical Significance Testing**: T-tests for comparing model performance
- **Multi-Model Comparison**: Cross-provider performance analysis
- **Custom Visualizations**: Line plots showing model evolution, heatmaps for performance matrices
- **Enhanced Metrics**: Beyond basic accuracy - includes sensitivity, specificity, and significance testing

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is intended for research and educational purposes. Please ensure compliance with medical AI regulations in your jurisdiction.

## Acknowledgments

This work builds upon and extends the pioneering research by Jinge Wang on dermoscopic image classification using GPT-4V with in-context learning. We gratefully acknowledge the foundational contributions of the original work:

**Original Repository**: [Dermoscopic-Image-ICL-GPT4](https://github.com/JingeW/Dermoscopic-Image-ICL-GPT4) by Jinge Wang

### Code Attribution
- **Data Processing Pipeline**: Uses Jinge Wang's original data selection, resizing, and labeling methodology
- **Workflow Foundation**: Follows the same preprocessing steps and data structure
- **API Calling Framework**: Modified and extended from Jinge's original GPT-4 Turbo implementation
- **Dataset**: Same ISIC dermoscopic images used in the original study

### Our Extensions
- **Multi-Model API Implementation**: Rewrote API calling for 9 OpenAI variants + Gemini + Mistral
- **Statistical Analysis**: Added t-test implementation for significance testing
- **Custom Visualization**: Developed new plotting pipeline (line plots, heatmaps)
- **Enhanced Analysis**: Custom analytics for multi-provider model comparison

**Related Publications**:
- Wang J, Hu G. Boosting GPT-4V's Accuracy in Dermoscopic Classification with Few-Shot Learning. *J Am Acad Dermatol*. 2024;91(6):E165–E166

## Citation

If you use this code in your research, please cite our work and acknowledge the original foundation:

```bibtex
@article{akhter2025evolving,
  title={Evolving performance of GPT models in dermoscopic diagnosis. Comment on "comparative assessment of GPT-4 vision in dermoscopic image analysis"},
  author={Akhter, Halima and Nouyed, Mohammad Iqbal and Adjeroh, Donald A and Hu, Gangqing},
  note={Under review},
  year={2025}
}

@misc{dermoscopic_gpt_evolution,
  title={Dermoscopic GPT Evolution: Multi-Model AI Classification System},
  author={Akhter, Halima and Nouyed, Mohammad Iqbal and Adjeroh, Donald A and Hu, Gangqing},
  year={2025},
  url={https://github.com/your-username/Dermoscopic-GPT-Evolution},
  note={Extended work based on \url{https://github.com/JingeW/Dermoscopic-Image-ICL-GPT4}}
}
```

**Please also cite the original foundational work**:
```bibtex
@article{wang2024boosting,
  title={Boosting GPT-4V's Accuracy in Dermoscopic Classification with Few-Shot Learning},
  author={Wang, Jinge and Hu, Gangqing},
  journal={Journal of the American Academy of Dermatology},
  volume={91},
  number={6},
  pages={E165--E166},
  year={2024}
}
```

## Disclaimer

This tool is for research purposes only and should not be used for actual medical diagnosis. Always consult qualified medical professionals for health-related decisions.