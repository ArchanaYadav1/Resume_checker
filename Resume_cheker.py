import os
import pandas as pd
from pdfminer.high_level import extract_text # type: ignore
from sklearn.feature_extraction.text import TfidfVectorizer # type: ignore
from sklearn.metrics.pairwise import cosine_similarity # type: ignore

# Folder containing resumes
resume_folder = "resumes"

# Read Job Description
with open("resume_text.txt", "r", encoding="utf8") as file:
    job_description = file.read()

# Function to extract text from PDF
def extract_resume_text(pdf_path):
    text = extract_text(pdf_path)
    return text

# Store resume data
resume_texts = []
resume_names = []

# Read all resumes
for file in os.listdir(resume_folder):
    if file.endswith(".pdf"):
        path = os.path.join(resume_folder, file)
        text = extract_resume_text(path)
        
        resume_texts.append(text)
        resume_names.append(file)

# Add job description to list
documents = [job_description] + resume_texts

# Convert text to TF-IDF vectors
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(documents)

# Calculate similarity
similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

# Create result dataframe
results = pd.DataFrame({
    "Resume": resume_names,
    "Score": similarity
})

# Sort by score
results = results.sort_values(by="Score", ascending=False)

print("\nResume Screening Results\n")
print(results)