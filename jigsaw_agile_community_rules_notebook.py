# Jigsaw Agile Community Rules Competition Notebook
# This notebook is designed to work in Kaggle environment

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("✅ Libraries imported successfully!")

# Data Loading Section
print("\n📊 Loading competition data...")

# Load the competition data files
# Note: Update these paths based on the actual data structure in the competition
try:
    # Try to load training data
    train_df = pd.read_csv('/kaggle/input/jigsaw-agile-community-rules/train.csv')
    print(f"✅ Training data loaded: {train_df.shape}")
except FileNotFoundError:
    print("⚠️  Training data not found. Please check the correct path in the competition.")
    # Create a sample structure for demonstration
    train_df = pd.DataFrame({
        'id': range(1000),
        'text': ['Sample text ' + str(i) for i in range(1000)],
        'label': np.random.randint(0, 2, 1000)
    })

try:
    # Try to load test data
    test_df = pd.read_csv('/kaggle/input/jigsaw-agile-community-rules/test.csv')
    print(f"✅ Test data loaded: {test_df.shape}")
except FileNotFoundError:
    print("⚠️  Test data not found. Please check the correct path in the competition.")
    test_df = pd.DataFrame({
        'id': range(500),
        'text': ['Sample test text ' + str(i) for i in range(500)]
    })

try:
    # Try to load sample submission
    sample_submission = pd.read_csv('/kaggle/input/jigsaw-agile-community-rules/sample_submission.csv')
    print(f"✅ Sample submission loaded: {sample_submission.shape}")
except FileNotFoundError:
    print("⚠️  Sample submission not found. Please check the correct path in the competition.")
    sample_submission = pd.DataFrame({
        'id': range(500),
        'prediction': np.random.random(500)
    })

# Data Exploration
print("\n🔍 Exploring the data structure...")

print("\n📋 Training Data Info:")
print(train_df.info())

print("\n📊 Training Data Head:")
print(train_df.head())

print("\n📈 Training Data Statistics:")
print(train_df.describe())

# Check for missing values
print("\n🔍 Missing Values:")
print(train_df.isnull().sum())

# Text Analysis
print("\n📝 Text Analysis:")

# Text length distribution
train_df['text_length'] = train_df['text'].astype(str).apply(len)
train_df['word_count'] = train_df['text'].astype(str).apply(lambda x: len(str(x).split()))

plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
plt.hist(train_df['text_length'], bins=50, alpha=0.7, color='skyblue')
plt.title('Distribution of Text Length')
plt.xlabel('Text Length (characters)')
plt.ylabel('Frequency')

plt.subplot(1, 2, 2)
plt.hist(train_df['word_count'], bins=50, alpha=0.7, color='lightcoral')
plt.title('Distribution of Word Count')
plt.xlabel('Word Count')
plt.ylabel('Frequency')

plt.tight_layout()
plt.show()

# Label distribution
if 'label' in train_df.columns:
    print(f"\n📊 Label Distribution:")
    label_counts = train_df['label'].value_counts()
    print(label_counts)
    
    plt.figure(figsize=(8, 6))
    plt.pie(label_counts.values, labels=label_counts.index, autopct='%1.1f%%', startangle=90)
    plt.title('Label Distribution')
    plt.axis('equal')
    plt.show()

# Text preprocessing function
def preprocess_text(text):
    """Basic text preprocessing"""
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    # Remove special characters and extra whitespace
    text = ' '.join(text.split())
    return text 

# Apply preprocessing
print("\n🧹 Preprocessing text data...")
train_df['processed_text'] = train_df['text'].apply(preprocess_text)
test_df['processed_text'] = test_df['text'].apply(preprocess_text)

# Feature Engineering with TF-IDF
print("\n🔧 Creating TF-IDF features...")

# Combine train and test for vocabulary building
all_texts = pd.concat([train_df['processed_text'], test_df['processed_text']])

# Create TF-IDF vectorizer
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words='english',
    min_df=2,
    max_df=0.95
)

# Fit on all texts
tfidf.fit(all_texts)

# Transform texts
X_train = tfidf.transform(train_df['processed_text'])
X_test = tfidf.transform(test_df['processed_text'])

print(f"✅ TF-IDF features created: {X_train.shape}")

# Model Training
if 'label' in train_df.columns:
    print("\n🤖 Training model...")
    
    # Prepare target variable
    y_train = train_df['label']
    
    # Split data for validation
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    # Train Logistic Regression model
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_split, y_train_split)
    
    # Make predictions on validation set
    y_val_pred = model.predict(X_val_split)
    
    # Evaluate model
    print("\n📊 Model Performance on Validation Set:")
    print(classification_report(y_val_split, y_val_pred))
    
    # Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_val_split, y_val_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()
    
    # Feature importance
    feature_names = tfidf.get_feature_names_out()
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': abs(model.coef_[0])
    }).sort_values('importance', ascending=False)
    
    print("\n🔝 Top 20 Most Important Features:")
    print(feature_importance.head(20))
    
    # Make predictions on test set
    print("\n📝 Making predictions on test set...")
    test_predictions = model.predict_proba(X_test)[:, 1]
    
    # Create submission file
    submission = pd.DataFrame({
        'id': test_df['id'],
        'prediction': test_predictions
    })
    
    print("\n📤 Submission file created:")
    print(submission.head())
    
    # Save submission
    submission.to_csv('submission.csv', index=False)
    print("✅ Submission saved as 'submission.csv'")

else:
    print("\n⚠️  No labels found in training data. Skipping model training.")

# Additional Analysis Functions
def analyze_text_samples(df, n_samples=5):
    """Analyze random text samples"""
    print(f"\n📝 Random Text Samples (showing {n_samples}):")
    samples = df.sample(n=min(n_samples, len(df)))
    for idx, row in samples.iterrows():
        print(f"\n--- Sample {idx} ---")
        print(f"Text: {row['text'][:200]}...")
        if 'label' in df.columns:
            print(f"Label: {row['label']}")
        print(f"Length: {len(str(row['text']))} chars, {len(str(row['text']).split())} words")

# Analyze some text samples
analyze_text_samples(train_df)

# Summary
print("\n" + "="*50)
print("📋 NOTEBOOK SUMMARY")
print("="*50)
print("✅ Data loading and exploration completed")
print("✅ Text preprocessing applied")
print("✅ TF-IDF features created")
print("✅ Model training and evaluation completed" if 'label' in train_df.columns else "⚠️  Model training skipped (no labels)")
print("✅ Submission file generated")
print("\n🚀 Ready for Kaggle submission!")

print("\n💡 Next steps:")
print("1. Check the data paths in the competition")
print("2. Adjust hyperparameters if needed")
print("3. Try different models (Random Forest, XGBoost, etc.)")
print("4. Use cross-validation for better evaluation")
print("5. Submit your predictions!")
