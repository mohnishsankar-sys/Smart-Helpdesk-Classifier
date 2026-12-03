import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import joblib

BASE=Path(__file__).parent
DATA=BASE/"dataset"/"tickets.csv"
MODEL_DIR=BASE/"models"
MODEL_DIR.mkdir(exist_ok=True)

def evaluate_models(X_train, X_test, y_train, y_test, target_name):
    models={
        "Logistic Regression": Pipeline([
            ("tfidf",TfidfVectorizer(lowercase=True,stop_words="english",ngram_range=(1,2))),
            ("classifier",LogisticRegression(max_iter=1000,class_weight="balanced"))
        ]),
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf",TfidfVectorizer(lowercase=True,stop_words="english",ngram_range=(1,2))),
            ("classifier",MultinomialNB())
        ])
    }
    results={}
    best_model=None
    best_score=-1
    for name,model in models.items():
        model.fit(X_train,y_train)
        predictions=model.predict(X_test)
        score=f1_score(y_test,predictions,average="weighted",zero_division=0)
        results[name]={
            "accuracy":float(accuracy_score(y_test,predictions)),
            "precision":float(precision_score(y_test,predictions,average="weighted",zero_division=0)),
            "recall":float(recall_score(y_test,predictions,average="weighted",zero_division=0)),
            "f1_score":float(score),
            "classification_report":classification_report(y_test,predictions,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(y_test,predictions).tolist(),
            "labels":sorted(list(set(y_test)))
        }
        print(f"\n{target_name} - {name}")
        print(classification_report(y_test,predictions,zero_division=0))
        if score>best_score:
            best_score=score
            best_model=model
            best_name=name
    joblib.dump(best_model,MODEL_DIR/f"{target_name.lower()}_model.pkl")
    results["best_model"]=best_name
    return results

def main():
    if not DATA.exists():
        print("Dataset not found. Run: python generate_dataset.py")
        return
    df=pd.read_csv(DATA).dropna()
    X=df["ticket_text"].astype(str)
    category_results={}
    priority_results={}
    # Separate target models, with stratified split to preserve class distribution
    X_train,X_test,y_train,y_test=train_test_split(X,df["category"],test_size=0.2,random_state=42,stratify=df["category"])
    category_results=evaluate_models(X_train,X_test,y_train,y_test,"category")
    X_train,X_test,y_train,y_test=train_test_split(X,df["priority"],test_size=0.2,random_state=42,stratify=df["priority"])
    priority_results=evaluate_models(X_train,X_test,y_train,y_test,"priority")
    all_results={"category":category_results,"priority":priority_results}
    with open(MODEL_DIR/"metrics.json","w") as f:
        json.dump(all_results,f,indent=2)
    print("\nTraining complete. Best category model:",category_results["best_model"])
    print("Best priority model:",priority_results["best_model"])
    print("Saved model files in models/")

if __name__=="__main__":
    main()
