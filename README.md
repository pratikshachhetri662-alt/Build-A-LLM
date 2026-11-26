# From Internet Text to an AI Assistant

## Project Overview

This project explores how large language models are developed,
trained and used as AI assistants. It combines practical
experiments with theoretical concepts related to generative AI.

## Project Stages

1. Training data collection using the FineWeb dataset.
2. Text representation using bits, bytes and tokenization.
3. Training a small causal transformer locally using Python.
4. Comparing base models and instruction-tuned assistants.
5. Exploring supervised fine-tuning data using OpenAssistant.
6. Investigating hallucinations, thinking modes and tool use.
7. Running a language model locally using LM Studio.

## Tools and Technologies

- Python and PyTorch
- Hugging Face
- CyberChef
- Tiktokenizer
- ChatGPT
- LM Studio
- GitHub

## Experimental Results

- Collected 10 documents from the FineWeb dataset.
- Tokenized the corpus into 4,731 tokens.
- Trained a small transformer on CPU for approximately 60 seconds.
- Completed 6,940 training steps with a final loss of 0.057897.
- Generated 100 completions using a corpus-based prompt.
- Compared base and instruction-tuned language models.
- Extracted three question-answer pairs from OpenAssistant.
- Improved factual accuracy by providing relevant article context.
- Obtained the correct profit of EUR 930.46 in all four tests.
- Verified decimal comparison and character tasks using Python.
- Successfully ran SmolLM2-135M-Instruct locally in LM Studio.

## Limitations

- The small training corpus limits vocabulary and generalization.
- The sky completion experiment failed because of unseen tokens.
- Small language models produced inaccurate and fabricated answers.
- The calculation experiment cannot establish overall differences
  between thinking and non-thinking models.
- Exact underlying model versions were not independently verified.
- The local model generated text but failed to produce a pelican joke.

## Conclusion

The experiments demonstrate the differences between training,
inference, instruction-following, contextual information and
external tool use. They also illustrate why AI-generated outputs
require verification, particularly in business applications.

## Reproducing the Training

Install the dependencies listed in requirements.txt and run:

    python train.py

The sampling scripts can be executed using:

    python sample_sky.py
    python sample_corpus.py

The repository includes the experimental outputs, training logs,
model checkpoint, loss plot and local inference screenshot.
