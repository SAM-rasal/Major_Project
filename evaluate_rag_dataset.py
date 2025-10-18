import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import nltk
import numpy as np

# ====================================================================
# --- NLTK Data Check/Download (CRITICAL FIX for your LookupError) ---
# This block catches the LookupError when data is missing and downloads it.
# ====================================================================
try:
    # Check for 'punkt' (needed for word_tokenize)
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("NLTK resource 'punkt' not found. Downloading...")
    nltk.download('punkt', quiet=True)

try:
    # Check for 'wordnet' (needed for METEOR)
    nltk.data.find('corpora/wordnet')
except LookupError:
    print("NLTK resource 'wordnet' not found. Downloading...")
    nltk.download('wordnet', quiet=True)

print("NLTK data check complete.")

# ----------- STEP 1: Load Dataset -----------
FILE_NAME = "New_dataset.csv"
try:
    # Assuming the file is accessible in the current working directory
    df = pd.read_csv(FILE_NAME)
except FileNotFoundError:
    # Using the path from your previous attempt for clarity, but you should
    # ensure your script is run from the directory containing the file.
    # If the file is not in the same directory, you must use the full path.
    # Example: df = pd.read_csv(r"C:\Users\Samruddhi\OneDrive\Desktop\Major_Project\healthcare_rag_qa_dataset.csv")
    print(f"\nERROR: File '{FILE_NAME}' not found. Please check the path.")
    exit()

# Rename columns based on your dataset structure
# Original: 'Query', 'Ground_truth', 'Generated_answer'
df = df.rename(columns={
    'Ground_truth': 'ground_truth',
    'Generated_answer': 'generated'
})

# Clean and filter data
df = df.dropna(subset=['ground_truth', 'generated'])
df['ground_truth'] = df['ground_truth'].astype(str).str.strip()
df['generated'] = df['generated'].astype(str).str.strip()
df = df[(df['ground_truth'].str.len() > 0) & (df['generated'].str.len() > 0)]

print(f"Dataset loaded and cleaned. Evaluating {len(df)} valid samples.")

# ----------- STEP 2: Metric Functions & Initializations -----------

def exact_match(pred, ref):
    """Checks for exact match (case-insensitive)."""
    return int(pred.lower() == ref.lower())

def f1_score_simple(pred, ref):
    """Simple token-overlap F1 score."""
    pred_tokens = pred.lower().split()
    ref_tokens = ref.lower().split()
    common = len(set(pred_tokens) & set(ref_tokens))
    if common == 0: return 0.0
    precision = common / len(pred_tokens) if len(pred_tokens) > 0 else 0.0
    recall = common / len(ref_tokens) if len(ref_tokens) > 0 else 0.0
    if precision + recall == 0: return 0.0
    return 2 * precision * recall / (precision + recall)

def cosine_sim(pred, ref):
    """Computes TF-IDF Cosine Similarity."""
    if not pred or not ref: return 0.0
    vect = TfidfVectorizer(stop_words='english').fit([pred, ref])
    tfidf = vect.transform([pred, ref])
    return cosine_similarity(tfidf[0], tfidf[1])[0][0]

def meteor_scorer(hypothesis, reference):
    """Computes METEOR score using NLTK word_tokenize."""
    # METEOR expects reference(s) as a list of lists of tokens
    return meteor_score([nltk.word_tokenize(reference)], nltk.word_tokenize(hypothesis))

# Initialize scorers outside the loop
rouge_scorer_obj = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
smooth_func = SmoothingFunction().method1

# ----------- STEP 3: Compute Metrics -----------
results = []
for index, row in df.iterrows():
    ref = row['ground_truth']
    pred = row['generated']

    try:
        # Intrinsic Metrics
        em = exact_match(pred, ref)
        f1 = f1_score_simple(pred, ref)
        cos = cosine_sim(pred, ref)
        
        # N-gram Overlap Metrics
        bleu = sentence_bleu([ref.split()], pred.split(), smoothing_function=smooth_func)
        rouge_l = rouge_scorer_obj.score(ref, pred)['rougeL'].fmeasure
        
        # Word-Overlap Metric (Requires NLTK data)
        meteor = meteor_scorer(pred, ref)
        
        # Embedding-based Metric
        P, R, F1 = bert_score([pred], [ref], lang="en", verbose=False, device='cpu') 
        bert_f1 = F1.mean().item()

    except Exception as e:
        # Fallback for any calculation error
        # print(f"Error calculating metrics for row {index}: {e}") # Debugging
        bleu = rouge_l = meteor = bert_f1 = cos = f1 = em = 0.0

    results.append({
        'BLEU': bleu,
        'ROUGE-L': rouge_l,
        'METEOR': meteor,
        'BERTScore': bert_f1,
        'Cosine Similarity (TF-IDF)': cos,
        'F1 Score (Simple)': f1,
        'Exact Match': em
    })

# ----------- STEP 4: Overall Metrics -----------
metrics_df = pd.DataFrame(results)
avg_scores = metrics_df.mean(numeric_only=True)

print("\n" + "="*45)
print("===== OVERALL AGGREGATE EVALUATION METRICS =====")
print("="*45)
for metric, score in avg_scores.items():
    print(f"{metric:<30}: {score:.4f}")
print("="*45)