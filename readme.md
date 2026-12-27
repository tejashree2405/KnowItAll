# KnowItAll — Private, On-Device Academic Intelligence Assistant

KnowItAll is a fully local, offline-capable Retrieval-Augmented Generation (RAG) assistant that answers questions over the AICTE Model Curriculum for UG Degree Course in Robotics & Artificial Intelligence Engineering (2023) (200+ pages). Every answer displays the PDF page number and expandable source passages, and the assistant refuses to answer when supporting evidence is absent.

## Runtime Note
The initial assignment specification suggested llama.cpp; this implementation uses Ollama (http://127.0.0.1:11434) running qwen3:1.7b for native Windows stability and reproducibility. All inference stays strictly on localhost with zero cloud APIs or external calls.

## Tech Stack
- Language & Runtime: Python 3.11, Ollama (qwen3:1.7b)
- PDF Extraction & Retrieval: PyMuPDF (pymupdf), BM25 (rank_bm25)
- UI: Streamlit
- Benchmarking & Evaluation: pandas, psutil, requests

## Repository Structure

```text
KnowItAll/
├── README.md
├── app.py
├── rag.py
├── local_llm.py
├── benchmark.py
├── evaluation.py
├── requirements.txt
├── data/
│   └── aicte_robotics_ai_curriculum.pdf
└── evaluation/
    ├── questions.csv
    ├── baseline_results.csv
    ├── baseline_results_graded.csv
    ├── variant_350_results.csv
    ├── variant_350_results_graded.csv
    └── comparison.csv
```

## Run Locally in Under 10 Minutes (Windows PowerShell)

1. Install Ollama and pull the model
   winget install -e --id Ollama.Ollama
   ollama pull qwen3:1.7b

2. Create virtual environment and install dependencies
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt

3. Place the curriculum PDF
   Download the AICTE Model Curriculum for UG Degree Course in Robotics & Artificial Intelligence Engineering (2023) from:
   https://fliphtml5.com/jfjx/absz/Model_Curriculum_for_UG_Degree_Course_in_Robotics_and_Artificial_Intelligence/
   Save it at: data/aicte_robotics_ai_curriculum.pdf

4. Launch the Streamlit assistant
   streamlit run app.py
   Confirm the sidebar reports Local Ollama: Online.

5. Run benchmarks and regenerate the comparison table
   python benchmark.py --chunk-size 500 --output evaluation\baseline_results.csv
   python benchmark.py --chunk-size 350 --output evaluation\variant_350_results.csv
   python evaluation.py

## Evaluation Summary (Warm-Run, 25 Manually Graded Questions)
Fixed configuration: qwen3:1.7b, BM25, overlap=80 words, top_k=3, temperature=0.1, threshold=4.0, 1 warm-up call before timing.

Variant              | Mode     | Accuracy (%) | Strict Accuracy (%) | Partial (0.5) | Citation Accuracy (%) | Hallucination Rate (%) | Avg Response Time (s) | Peak Ollama RSS (MB)
baseline_500_words   | warm-run | 58.0         | 48.0                | 5             | 45.0                  | 28.0                   | 36.35                 | 1612.14
variant_350_words    | warm-run | 56.0         | 44.0                | 6             | 35.0                  | 28.0                   | 20.98                 | 1637.05

Reducing chunk size from 500 to 350 words cut average response time by ~42% (36.35s to 20.98s) at nearly the same RAM footprint, while slightly lowering overall accuracy and citation accuracy because smaller chunks split multi-line course and table context.

## Security & Scope Note
On-device inference keeps PDFs and prompts off external cloud APIs, reducing external data transmission. Production institutional deployments still require device security, user access controls, and data governance.
