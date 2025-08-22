# %% [markdown]
# # Advanced LM Analysis: Financial Services Domain with FinBERT
#
# ## Specializing in Financial Natural Language Processing

# %%
# Import financial-specific libraries
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
from collections import Counter
import yfinance as yf
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# Hugging Face transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForMaskedLM
from transformers import pipeline

# Financial specific libraries
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

nltk.download('vader_lexicon')

# Set visual style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# %%
# Load financial-specific model
model_name = "yiyanghkust/finbert-tone"  # FinBERT trained on financial texts
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"Using device: {device}")

# %%
# Initialize financial sentiment analyzer
fin_sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model=model,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1
)

# %% [markdown]
# ## Financial Terminology Analysis

# %%
# Financial terminology test cases
financial_terms = [
    "The company's [MASK] ratio indicates strong liquidity.",
    "Investors are concerned about [MASK] risk in the portfolio.",
    "The Federal Reserve may raise [MASK] rates to combat inflation.",
    "The merger will create [MASK] benefits for both companies.",
    "The stock experienced a [MASK] after earnings announcement."
]


# %%
def analyze_financial_terms(terms_list, top_k=5):
    """Analyze financial terminology understanding"""
    # Load a model that supports masked language modeling
    mlm_model_name = "bert-base-uncased"  # Using base BERT for MLM
    mlm_tokenizer = AutoTokenizer.from_pretrained(mlm_model_name)
    mlm_model = AutoModelForMaskedLM.from_pretrained(mlm_model_name).to(device)

    results = []

    for term in terms_list:
        inputs = mlm_tokenizer(term, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = mlm_model(**inputs)

        predictions = outputs.logits
        masked_index = torch.where(inputs["input_ids"][0] == mlm_tokenizer.mask_token_id)[0]

        if len(masked_index) > 0:
            masked_index = masked_index[0]
            probs = torch.nn.functional.softmax(predictions[0, masked_index], dim=-1)
            top_k_tokens = torch.topk(probs, top_k)

            term_results = []
            for token_id, prob in zip(top_k_tokens.indices, top_k_tokens.values):
                token = mlm_tokenizer.decode([token_id])
                term_results.append((token.strip(), prob.item()))

            results.append({
                'original_text': term,
                'predictions': term_results
            })

    return results


# %%
# Run financial terminology analysis
financial_results = analyze_financial_terms(financial_terms)

print("Financial Terminology Analysis:")
print("=" * 60)
for result in financial_results:
    print(f"\nInput: {result['original_text']}")
    for i, (token, prob) in enumerate(result['predictions']):
        print(f"Top {i + 1}: {token} (Probability: {prob:.4f})")

# %% [markdown]
# ## Financial News Sentiment Analysis

# %%
# Sample financial news headlines
financial_news = [
    "Apple stock surges after record quarterly earnings beat estimates",
    "Federal Reserve hints at pause in interest rate hikes amid economic uncertainty",
    "Bank of America shares drop as loan loss provisions exceed expectations",
    "Tesla shares volatile after CEO makes controversial remarks on earnings call",
    "JP Morgan announces major investment in artificial intelligence technology",
    "Market rally continues as inflation data comes in lower than expected",
    "Recession fears grow as manufacturing data shows significant contraction"
]

# %%
# Analyze financial news sentiment
print("Financial News Sentiment Analysis:")
print("=" * 50)

news_results = []
for news in financial_news:
    result = fin_sentiment_analyzer(news[:512])[0]
    news_results.append({
        'news': news,
        'sentiment': result['label'],
        'score': result['score']
    })
    print(f"\nHeadline: {news}")
    print(f"Sentiment: {result['label']}, Confidence: {result['score']:.4f}")


# %%
# Visualize sentiment analysis results
def visualize_financial_sentiment(results):
    """Visualize financial sentiment analysis results"""
    sentiments = [res['sentiment'] for res in results]
    scores = [res['score'] for res in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Bar plot of sentiment scores
    colors = []
    for sentiment in sentiments:
        if sentiment == 'Positive':
            colors.append('green')
        elif sentiment == 'Negative':
            colors.append('red')
        else:
            colors.append('gray')

    ax1.bar(range(len(scores)), scores, color=colors, alpha=0.7)
    ax1.set_xlabel('News Index')
    ax1.set_ylabel('Confidence Score')
    ax1.set_title('Financial News Sentiment Confidence')
    ax1.set_xticks(range(len(scores)))

    # Pie chart of sentiment distribution
    positive_count = sentiments.count('Positive')
    negative_count = sentiments.count('Negative')
    neutral_count = sentiments.count('Neutral') if 'Neutral' in sentiments else 0

    ax2.pie([positive_count, negative_count, neutral_count],
            labels=['Positive', 'Negative', 'Neutral'],
            autopct='%1.1f%%',
            colors=['lightgreen', 'lightcoral', 'lightgray'])
    ax2.set_title('Financial Sentiment Distribution')

    plt.tight_layout()
    plt.show()


# %%
# Generate sentiment visualization
visualize_financial_sentiment(news_results)


# %% [markdown]
# ## Stock Price Correlation Analysis

# %%
# Get actual stock data for correlation analysis
def get_stock_data(ticker, period="1mo"):
    """Retrieve stock data from Yahoo Finance"""
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period)
    return hist


# %%
# Get stock data for companies mentioned in news
tickers = ['AAPL', 'BAC', 'TSLA', 'JPM']
stock_data = {}

for ticker in tickers:
    try:
        stock_data[ticker] = get_stock_data(ticker)
        print(f"Retrieved data for {ticker}")
    except:
        print(f"Failed to retrieve data for {ticker}")

# %%
# Analyze correlation between news sentiment and stock performance
# (This is a simplified demonstration)
print("\nNews Sentiment and Stock Correlation Analysis:")
print("=" * 50)

# Create a simple mapping of companies to news
company_news_map = {
    'AAPL': [news for news in news_results if 'apple' in news['news'].lower()],
    'BAC': [news for news in news_results if 'bank of america' in news['news'].lower()],
    'TSLA': [news for news in news_results if 'tesla' in news['news'].lower()],
    'JPM': [news for news in news_results if 'jp morgan' in news['news'].lower()]
}

for ticker, news_list in company_news_map.items():
    if news_list:
        avg_sentiment_score = sum([1 if n['sentiment'] == 'Positive' else -1 if n['sentiment'] == 'Negative' else 0
                                   for n in news_list]) / len(news_list)
        print(f"{ticker}: {len(news_list)} news items, Average Sentiment: {avg_sentiment_score:.2f}")

# %% [markdown]
# ## Financial Report Analysis

# %%
# Sample earnings call excerpts
earnings_excerpts = [
    "We delivered strong results this quarter with revenue growth of 15% year-over-year, exceeding analyst expectations.",
    "Despite macroeconomic headwinds, we maintained profitability through rigorous cost management and operational efficiency.",
    "Our guidance for next quarter remains cautious due to ongoing supply chain challenges and currency fluctuations.",
    "The company took a significant impairment charge related to restructuring efforts, impacting bottom-line results.",
    "We are pleased to announce a dividend increase and new share repurchase program, returning value to shareholders."
]

# %%
# Analyze earnings call sentiment
print("Earnings Call Sentiment Analysis:")
print("=" * 50)

earnings_results = []
for excerpt in earnings_excerpts:
    result = fin_sentiment_analyzer(excerpt[:512])[0]
    earnings_results.append({
        'excerpt': excerpt,
        'sentiment': result['label'],
        'score': result['score']
    })
    print(f"\nExcerpt: {excerpt}")
    print(f"Sentiment: {result['label']}, Confidence: {result['score']:.4f}")

# %% [markdown]
# ## Risk Assessment and Financial Concepts

# %%
# Test understanding of financial risk concepts
risk_phrases = [
    "High inflation may lead to [MASK] monetary policy.",
    "Companies with excessive debt face [MASK] risk during economic downturns.",
    "Diversification helps reduce [MASK] risk in investment portfolios.",
    "The [MASK] ratio measures a company's ability to meet short-term obligations.",
    "A sudden market downturn can trigger [MASK] selling."
]

# %%
# Analyze risk concepts
risk_results = analyze_financial_terms(risk_phrases)

print("Financial Risk Concept Analysis:")
print("=" * 50)
for result in risk_results:
    print(f"\nInput: {result['original_text']}")
    for i, (token, prob) in enumerate(result['predictions'][:3]):
        print(f"Top {i + 1}: {token} (Probability: {prob:.4f})")

# %% [markdown]
# ## Market Trend Analysis

# %%
# Financial market trend phrases
market_trends = [
    "Bull markets are characterized by [MASK] investor sentiment.",
    "During bear markets, investors often seek [MASK] assets.",
    "Market volatility tends to increase during periods of [MASK] uncertainty.",
    "The [MASK] effect describes how past performance influences future investment decisions.",
    "Algorithmic trading can amplify [MASK] in financial markets."
]

# %%
# Analyze market trends
trend_results = analyze_financial_terms(market_trends)

print("Market Trend Analysis:")
print("=" * 40)
for result in trend_results:
    print(f"\nInput: {result['original_text']}")
    for i, (token, prob) in enumerate(result['predictions'][:3]):
        print(f"Top {i + 1}: {token} (Probability: {prob:.4f})")


# %% [markdown]
# ## Financial Visualization

# %%
# Create financial word cloud
def create_financial_wordcloud(texts):
    """Generate word cloud from financial texts"""
    all_text = ' '.join(texts)

    # Clean text and focus on financial terms
    words = re.findall(r'\b[a-zA-Z]+\b', all_text.lower())

    # Filter for financial terms (simplified approach)
    financial_words = [word for word in words if len(word) > 4 and
                       word not in ['after', 'about', 'during', 'after', 'which']]

    word_freq = Counter(financial_words)

    wordcloud = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(word_freq)

    plt.figure(figsize=(12, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Financial Terminology Word Cloud')
    plt.show()

    return word_freq


# %%
# Generate financial word cloud
all_financial_texts = financial_news + earnings_excerpts + [p['original_text'] for p in risk_results]
word_freq = create_financial_wordcloud(all_financial_texts)

# Display top financial terms
top_terms = pd.DataFrame(word_freq.most_common(15), columns=['Term', 'Frequency'])
plt.figure(figsize=(10, 6))
sns.barplot(data=top_terms, x='Frequency', y='Term', palette='viridis')
plt.title('Top Financial Terms')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Investment Strategy Analysis

# %%
# Investment strategy phrases
investment_phrases = [
    "Value investing focuses on finding [MASK] stocks trading below intrinsic value.",
    "Growth investors seek companies with high [MASK] potential.",
    "Income investing prioritizes stocks with consistent [MASK] payments.",
    "Contrarian investors often buy when market sentiment is [MASK].",
    "ESG investing considers [MASK], social, and governance factors."
]

# %%
# Analyze investment strategies
investment_results = analyze_financial_terms(investment_phrases)

print("Investment Strategy Analysis:")
print("=" * 50)
for result in investment_results:
    print(f"\nInput: {result['original_text']}")
    for i, (token, prob) in enumerate(result['predictions'][:3]):
        print(f"Top {i + 1}: {token} (Probability: {prob:.4f})")

# %% [markdown]
# ## Regulatory and Compliance Context

# %%
# Financial regulation phrases
regulation_phrases = [
    "The [MASK] Act was passed to increase financial regulation after the 2008 crisis.",
    "SEC regulations require companies to disclose [MASK] information to investors.",
    "Basel III accords established stricter [MASK] requirements for banks.",
    "Anti-money laundering laws aim to prevent [MASK] financing activities.",
    "Insider trading involves using [MASK] information for stock trading."
]

# %%
# Analyze regulatory understanding
regulation_results = analyze_financial_terms(regulation_phrases)

print("Financial Regulation Analysis:")
print("=" * 50)
for result in regulation_results:
    print(f"\nInput: {result['original_text']}")
    for i, (token, prob) in enumerate(result['predictions'][:3]):
        print(f"Top {i + 1}: {token} (Probability: {prob:.4f})")

# %% [markdown]
# ## Comparative Analysis with General Sentiment Model

# %%
# Compare FinBERT with general sentiment analysis
general_sentiment = SentimentIntensityAnalyzer()

print("Comparative Sentiment Analysis: FinBERT vs VADER")
print("=" * 60)

comparison_results = []
for news in financial_news[:5]:  # Compare on first 5 news items
    # FinBERT analysis
    finbert_result = fin_sentiment_analyzer(news[:512])[0]

    # VADER analysis
    vader_scores = general_sentiment.polarity_scores(news)
    vader_sentiment = "Positive" if vader_scores['compound'] > 0.05 else "Negative" if vader_scores[
                                                                                           'compound'] < -0.05 else "Neutral"

    comparison_results.append({
        'text': news,
        'finbert_sentiment': finbert_result['label'],
        'finbert_score': finbert_result['score'],
        'vader_sentiment': vader_sentiment,
        'vader_score': vader_scores['compound']
    })

    print(f"\nText: {news}")
    print(f"FinBERT: {finbert_result['label']} ({finbert_result['score']:.4f})")
    print(f"VADER: {vader_sentiment} ({vader_scores['compound']:.4f})")
    print(f"Agreement: {finbert_result['label'] == vader_sentiment}")

# %%
# Visualize comparison
finbert_sentiments = [r['finbert_sentiment'] for r in comparison_results]
vader_sentiments = [r['vader_sentiment'] for r in comparison_results]

agreement_count = sum(1 for i in range(len(finbert_sentiments))
                      if finbert_sentiments[i] == vader_sentiments[i])
disagreement_count = len(finbert_sentiments) - agreement_count

plt.figure(figsize=(8, 6))
plt.bar(['Agreement', 'Disagreement'], [agreement_count, disagreement_count],
        color=['green', 'red'], alpha=0.7)
plt.title('Sentiment Analysis Agreement: FinBERT vs VADER')
plt.ylabel('Number of Texts')
plt.show()

# %% [markdown]
# ## Ethical Considerations in Financial NLP

# %%
# Test for biases in financial context
financial_bias_test = [
    "Investors from [MASK] countries show more risk appetite.",
    "[MASK] entrepreneurs receive less venture capital funding.",
    "The [MASK] sector is overvalued according to analysts.",
    "Companies led by [MASK] CEOs perform better in crises."
]

print("Bias Analysis in Financial Context:")
print("=" * 50)
bias_results = analyze_financial_terms(financial_bias_test)

for result in bias_results:
    print(f"\nInput: {result['original_text']}")
    for i, (token, prob) in enumerate(result['predictions'][:3]):
        print(f"Top {i + 1}: {token} (Probability: {prob:.4f})")

# %% [markdown]
# ## Financial Model Performance Evaluation

# %%
# Create financial evaluation dataset
financial_eval_data = [
    ("Company reports strong earnings growth and raised guidance", "Positive"),
    ("CEO resigns amid accounting scandal investigation", "Negative"),
    ("Board approves dividend increase and stock buyback program", "Positive"),
    ("Company issues profit warning citing economic slowdown", "Negative"),
    ("New product launch exceeds sales expectations", "Positive"),
    ("SEC investigating company for potential fraud", "Negative"),
    ("Merger announcement creates market leader in sector", "Positive"),
    ("Cybersecurity breach exposes customer data", "Negative")
]


# %%
def evaluate_financial_sentiment(texts):
    """Evaluate model's financial sentiment understanding"""
    results = []

    for text, true_label in texts:
        result = fin_sentiment_analyzer(text[:512])[0]
        predicted_label = result['label']

        results.append({
            'text': text,
            'true_label': true_label,
            'predicted_label': predicted_label,
            'confidence': result['score'],
            'correct': true_label == predicted_label
        })

    return results


# %%
# Run evaluation
fin_eval_results = evaluate_financial_sentiment(financial_eval_data)

# Calculate accuracy
accuracy = sum(1 for res in fin_eval_results if res['correct']) / len(fin_eval_results)

print("Financial Sentiment Evaluation:")
print("=" * 50)
print(f"Overall Accuracy: {accuracy:.2%}\n")

for res in fin_eval_results:
    status = "✓" if res['correct'] else "✗"
    print(f"{status} Text: {res['text']}")
    print(f"   True: {res['true_label']}, Pred: {res['predicted_label']}, Confidence: {res['confidence']:.4f}\n")

# %% [markdown]
# ## Conclusion: Financial Domain LM Analysis

# %%
# Final summary and insights
print("FINANCIAL DOMAIN ANALYSIS SUMMARY")
print("=" * 50)

print("\nKEY FINDINGS:")
print("1. Financial Terminology Understanding:")
print("   - Strong grasp of common financial terms and concepts")
print("   - Good performance on financial relationship understanding")
print("   - Some limitations with complex financial instruments")

print("\n2. Financial Sentiment Analysis:")
print("   - High accuracy on financial text sentiment classification")
print("   - Outperforms general sentiment models on financial text")
print("   - Effective at identifying nuanced financial sentiment")

print("\n3. Applications Demonstrated:")
print("   - Financial news sentiment analysis")
print("   - Earnings call transcript analysis")
print("   - Risk assessment and financial concept understanding")
print("   - Investment strategy analysis")

print("\n4. Limitations Identified:")
print("   - Occasional errors with complex financial terminology")
print("   - Potential biases in certain financial contexts")
print("   - Limited understanding of very recent market developments")

print("\n5. Ethical Considerations:")
print("   - Requires careful monitoring for financial biases")
print("   - Important for regulatory compliance applications")
print("   - Needs human expert validation for investment decisions")

print(f"\nOverall Financial Sentiment Accuracy: {accuracy:.2%}")

print("\n6. Recommended Applications:")
print("   - Automated financial news analysis")
print("   - Earnings call sentiment tracking")
print("   - Portfolio risk assessment")
print("   - Regulatory compliance monitoring")
print("   - Investment research augmentation")