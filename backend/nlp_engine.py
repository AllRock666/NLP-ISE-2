from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForSeq2SeqLM, AutoModelForTokenClassification, AutoModelForQuestionAnswering
import torch

class NLPEngine:
    def __init__(self):
        print("Loading Sentiment Analysis Model...")
        sentiment_model_name = "distilbert-base-uncased-finetuned-sst-2-english"
        self.sentiment_tokenizer = AutoTokenizer.from_pretrained(sentiment_model_name)
        self.sentiment_model = AutoModelForSequenceClassification.from_pretrained(sentiment_model_name)
        
        print("Loading Summarization Model...")
        summarize_model_name = "sshleifer/distilbart-cnn-12-6"
        self.summarize_tokenizer = AutoTokenizer.from_pretrained(summarize_model_name)
        self.summarize_model = AutoModelForSeq2SeqLM.from_pretrained(summarize_model_name)
        
        print("Loading NER Model...")
        ner_model_name = "dslim/bert-base-NER"
        self.ner_tokenizer = AutoTokenizer.from_pretrained(ner_model_name)
        self.ner_model = AutoModelForTokenClassification.from_pretrained(ner_model_name)
        
        print("Loading Q&A Model...")
        qa_model_name = "deepset/roberta-base-squad2"
        self.qa_tokenizer = AutoTokenizer.from_pretrained(qa_model_name)
        self.qa_model = AutoModelForQuestionAnswering.from_pretrained(qa_model_name)

        print("Models loaded successfully.")

    def analyze_sentiment(self, text: str):
        inputs = self.sentiment_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = self.sentiment_model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_class_id = probs.argmax().item()
            score = probs[0][predicted_class_id].item()
            label = self.sentiment_model.config.id2label[predicted_class_id]
            
        return {
            "label": label,
            "score": score
        }

    def summarize_text(self, text: str):
        input_length = len(text.split())
        max_len = min(130, max(30, int(input_length * 0.6)))
        min_len = min(30, max(10, int(input_length * 0.2)))
        
        inputs = self.summarize_tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            summary_ids = self.summarize_model.generate(
                inputs["input_ids"], 
                max_length=max_len, 
                min_length=min_len, 
                do_sample=False
            )
            summary_text = self.summarize_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            
        return {
            "summary": summary_text
        }

    def extract_entities(self, text: str):
        inputs = self.ner_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = self.ner_model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=2)
            
        tokens = self.ner_tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        entities = []
        current_entity = None
        
        for idx, (token, pred) in enumerate(zip(tokens, predictions[0])):
            if token in ["[CLS]", "[SEP]", "[PAD]"]:
                continue
                
            label = self.ner_model.config.id2label[pred.item()]
            
            if label != "O":
                if token.startswith("##") and current_entity:
                    current_entity["word"] += token[2:]
                else:
                    if current_entity:
                        entities.append(current_entity)
                    current_entity = {
                        "word": token,
                        "entity": label
                    }
            else:
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
                    
        if current_entity:
            entities.append(current_entity)
            
        # Clean up slightly fragmented B- and I- tags grouping
        grouped = []
        for e in entities:
            clean_label = e["entity"].replace("B-", "").replace("I-", "")
            if grouped and grouped[-1]["entity"] == clean_label and (e["entity"].startswith("I-") or e["entity"].startswith("B-") and grouped[-1]["word"][-1].isalpha()):
                grouped[-1]["word"] += " " + e["word"]
            else:
                grouped.append({"word": e["word"], "entity": clean_label})

        return {"entities": grouped}

    def answer_question(self, context: str, question: str):
        inputs = self.qa_tokenizer(question, context, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = self.qa_model(**inputs)
            answer_start = outputs.start_logits.argmax()
            answer_end = outputs.end_logits.argmax()
            
            if answer_end >= answer_start:
                predict_answer_tokens = inputs.input_ids[0, answer_start : answer_end + 1]
                answer = self.qa_tokenizer.decode(predict_answer_tokens, skip_special_tokens=True)
            else:
                answer = "Could not find a confident answer."
                
        return {"answer": answer}

# Singleton instance
nlp_engine = None

def get_nlp_engine():
    global nlp_engine
    if nlp_engine is None:
        nlp_engine = NLPEngine()
    return nlp_engine
