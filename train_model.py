import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset

# 1. LOAD AND PREPARE DATA
try:
    df = pd.read_csv("dataset.csv")
except Exception as e:
    print(f"Error reading CSV: {e}")
    exit()

# DEBUG: Print what the script actually sees
print("--- DEBUG INFO ---")
print(f"Columns found: {df.columns.tolist()}")

if 'label' not in df.columns:
    print("ERROR: Could not find a column named 'label'. Please check your CSV header.")
    exit()

print(f"Unique labels in CSV before processing: {df['label'].unique()}")
print("------------------")

# Clean: Convert to string, strip whitespace, and LOWERCASE
df['text'] = df['text'].astype(str).str.strip()
df['label'] = df['label'].astype(str).str.strip().str.lower()

# Maps text labels to numbers (0-3)
label_map = {
    "neutral": 0,
    "stress": 1,
    "anxiety": 2,
    "depression": 3
}

df['label'] = df['label'].map(label_map)

# Check for rows that failed to map
print(f"Rows before cleaning: {len(df)}")
df = df.dropna(subset=['label'])
print(f"Rows after cleaning (Valid labels only): {len(df)}")

if len(df) == 0:
    print("\nCRITICAL ERROR: All rows were dropped!")
    print("This means your CSV does not contain: neutral, stress, anxiety, or depression")
    exit()

# Force labels to be integers
df['label'] = df['label'].astype(int)

# Split into training (80%) and testing (20%) sets
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['text'].tolist(), df['label'].tolist(), test_size=0.2
)

# 2. TOKENIZATION
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)

# Create a Dataset object
class EmotionDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = EmotionDataset(train_encodings, train_labels)
val_dataset = EmotionDataset(val_encodings, val_labels)

# 3. LOAD PRE-TRAINED BERT MODEL
model = BertForSequenceClassification.from_pretrained(
    'bert-base-uncased', 
    num_labels=4 # UPDATED: We now have 4 categories (Neutral, Stress, Anxiety, Depression)
)

# 4. TRAINING CONFIGURATION
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,           
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    warmup_steps=500,             
    weight_decay=0.01,            
    logging_dir='./logs',
    logging_steps=10,
    eval_strategy="epoch" 
)

# 5. TRAIN!
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset
)

print("Starting Training...")
trainer.train()

# 6. SAVE THE MODEL
model.save_pretrained("./my_emotion_model")
tokenizer.save_pretrained("./my_emotion_model")

print("Training Complete! Model saved to ./my_emotion_model")