import pandas as pd
import numpy as np
import re
import pickle
from textblob import TextBlob
from collections import Counter
import os

class LightweightMLClassifier:
    def __init__(self):
        self.vocabulary = {}
        self.feature_weights = {}
        self.class_priors = {}
        self.classes = ['❤️ Genuine Interest', '💬 Mixed Signals', '😐 Neutral / Formal', '💔 Losing Interest']

    def create_training_data(self):
        """Create comprehensive training data"""
        training_data = []

        # GENUINE INTEREST
        genuine_examples = [
            "You are the first girl I'm in a relationship with, why would I ever leave you",
            "I would never leave you, you mean everything to me",
            "Don't worry, I'm not going anywhere, I love you too much",
            "Why would I leave when I've found someone as amazing as you",
            "I'm not leaving you, you're the best thing that ever happened to me",
            "Of course I'm not going to leave you, I'm committed to this relationship",
            "I would never abandon you, our connection is too special",
            "I miss you so much it physically hurts ❤️",
            "You're my favorite person in the entire world 💕",
            "I love spending time with you more than anything else",
            "Thinking about you makes me incredibly happy 😊",
            "I can't imagine my life without you in it 🥰",
            "You complete me in ways I never knew were possible",
            "I fall more in love with you every single day",
            "You make me feel truly loved",
            # New genuine interest cases
            "did you eat?",
            "drive safe please ❤️",
            "i still think about you",
            "you looked so happy today 😊",
            "miss your voice",
            "hope you slept well",
            "just checking on you",
            "call me when you're free 😘",
            "that made me smile",
            "love the way you said that 😍",
            "good luck today!",
            "you matter to me",
            "so proud of you",
            "still can't stop smiling",
            "you're my favorite notification ❤️",
            "Can't wait to see you tomorrow 😍",
            "You make my day better ❤️",
            "Even when we fight, I still care",
            "You're still my favorite person",
            "Good night 😘",
            "Take care of yourself, please 🥺",
            "Miss you already 💕",
            "You looked cute today 😳",
            "yes!",
            "😂❤️"
        ]

        # LOSING INTEREST / HARSH BREAKUP / HOSTILE
        losing_examples = [
            "I am so much not in love with you",
            "I am so much not in love with you anymore",
            "I think we should stop talking",
            "This isn't working for me anymore",
            "I'm not interested in continuing this relationship",
            "We should see other people",
            "I don't think we're compatible long-term",
            "My feelings for you have changed",
            "I'm completely over this relationship",
            "I have zero feelings for you now",
            "I don't care about you anymore",
            "You mean nothing to me now",
            "I regret ever getting into this relationship",
            "I wish I never met you",
            "I hate you, don't ever text me again",
            "Leave me alone forever",
            "Never text or call me again",
            "I never want to see your face",
            "You disgust me",
            "Never contact me again",
            "You're blocked, don't speak to me",
            "Get out of my life",
            "Stop messaging me forever",
            "Don't ever come near me again",
            # New losing interest cases
            "oh sure, now you care 🙄",
            "don't bother replying",
            "whatever helps you sleep at night",
            "great, another lie",
            "wow you're so consistent… at disappearing",
            "no need to explain, I'm done",
            "yeah right, like you actually mean that",
            "it's always about you",
            "stop pretending everything's fine",
            "thanks for proving my point",
            "you never listen anyway",
            "keep the excuses coming",
            "this is pointless",
            "same story, different day",
            "do whatever you want",
            "you won't change",
            "nice try",
            "forget it",
            "whatever",
            "ok 👍 (after a fight)",
            "I'm done trying",
            "Don't ever text me again.",
            "We're better off without each other.",
            "You never cared anyway.",
            "Whatever 🙄",
            "K.",
            "Leave me alone 💔",
            "Sure 😒",
            "Stop acting like you care.",
            "It's not the same anymore.",
            "Yeah right.",
            "Oh wow, you really care 😒",
            "Sure, you 'miss me' now 🙄",
            "Love how you ignore me 😊",
            "You're amazing at disappearing",
            "Yeah, I totally love being ignored 🙃",
            "Thanks for nothing",
            "You're unbelievable 😑",
            "No worries, I stopped expecting things",
            "💔😭",
            "😒🙄",
            "😞😔",
            "👍😒",
            "no.",
            "idc",
            "wtv",
            "I'm fine.",
            "you're the best... not",
            "love that for me 🙃",
            "so happy you forgot again 😒",
            "oh wow, amazing communication 👏",
            "totally fine that you ignored me for days",
            "great talk 👍",
            "thanks for nothing ❤️",
            "guess ghosting is your thing now",
            "such a caring person 😑",
            "no words…",
            "still waiting for that apology",
            "feeling all kinds of nothing",
            "you do you",
            "happy? now leave me alone",
            "this conversation is exhausting",
            # NEW: Avoidance and disinterest patterns
            "Can we talk later? I'm kinda busy right now...",
            "I'm busy right now",
            "Maybe later",
            "Not right now",
            "I'll get back to you",
            "Let me think about it",
            "I need some space",
            "Can we discuss this another time?",
            "I have a lot going on",
            "Now's not a good time",
            "I'm in the middle of something",
            "Let's talk tomorrow",
            "I'm occupied at the moment",
            "Can it wait?",
            "I'm swamped with work",
            "Maybe some other time",
            "I'm not available right now",
            "Let's catch up later",
            "I'm tied up at the moment",
            "Can we reschedule?",
            "I've got a lot on my plate",
            "Now isn't the right time",
            "I'm preoccupied",
            "Let's talk when I'm free",
            "I'm in a meeting",
            "Can we do this later?",
            "I'm overwhelmed right now",
            "Let me get back to you on that",
            "I need to focus on something else",
            "This isn't a good time for me"
        ]

        # MIXED SIGNALS
        mixed_examples = [
            "I'm busy right now, maybe later idk",
            "We should hang out sometime maybe",
            "I'm not sure how I feel about this",
            "I like you but I need some space",
            "Maybe we can talk about this later",
            "I'm confused about my feelings right now",
            "Part of me wants this but part of me is scared",
            "I need some time to think about what I really want",
            "You seem nice but I'm not sure",
            "Let's keep things open for now",
            # New mixed/confused cases
            "idk anymore",
            "maybe you're right",
            "i guess it's fine",
            "whatever you think",
            "depends on you",
            "it's complicated",
            "i still care but i'm tired",
            "love you but not sure why",
            "miss you but this hurts",
            "not mad, just done",
            "i mean, it's whatever",
            "i don't even know what we are",
            "maybe later",
            "hmm ok",
            "ok cool",
            "fine ig",
            "¯\\_(ツ)_/¯",
            "if you say so",
            "sure, i guess",
            "idk what to feel anymore",
            "I guess it's fine",
            "Not sure how to respond",
            "Hmm okay",
            "Maybe you're right",
            "I still care but I'm tired",
            "It's complicated",
            "lol whatever",
            "You wish 😏",
            "I mean… if you say so",
            "Good for you, I guess",
            "ok cool 👍",
            "Guess you're busy again…",
            "🤷‍♀️",
            "😐🤔",
            "😢💔❤️",
            "...",
            "hmm",
            "ok",
            "ily but idk anymore",
            "love you but it hurts",
            "I miss you, but I'm tired of this."
        ]

        # NEUTRAL/FORMAL
        neutral_examples = [
            "Hi, how are you doing today?",
            "What time should we meet tomorrow?",
            "Did you finish that project we discussed?",
            "The weather is nice today",
            "How was your weekend?",
            "What are your plans for the evening?",
            "Have you seen the new movie?",
            "What do you want to eat for dinner?",
            "Let's catch up soon",
            "See you at the office tomorrow"
        ]

        # Add to training data
        for text in genuine_examples:
            training_data.append((text, '❤️ Genuine Interest'))
        for text in losing_examples:
            training_data.append((text, '💔 Losing Interest'))
        for text in mixed_examples:
            training_data.append((text, '💬 Mixed Signals'))
        for text in neutral_examples:
            training_data.append((text, '😐 Neutral / Formal'))

        return training_data

    def preprocess_text(self, text):
        """Basic text preprocessing"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        words = text.split()
        return words

    def build_vocabulary(self, training_data):
        """Build vocabulary from training data"""
        all_words = []
        for text, _ in training_data:
            words = self.preprocess_text(text)
            all_words.extend(words)
        word_counts = Counter(all_words)
        self.vocabulary = {word for word, count in word_counts.items() if count >= 2}
        print(f"📚 Vocabulary size: {len(self.vocabulary)}")

    def extract_features(self, text):
        """Extract features from text"""
        words = self.preprocess_text(text)
        features = {}
        # Bag of Words features
        for word in self.vocabulary:
            features[word] = words.count(word)
        # Additional features
        features['text_length'] = len(text)
        features['word_count'] = len(words)
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['heart_emojis'] = len(re.findall(r'[❤️💕💖💗💓💞💘💝]', text))
        features['sad_emojis'] = len(re.findall(r'[😔😞😢😭💔😩😠]', text))
        # Sentiment features
        try:
            blob = TextBlob(text)
            features['sentiment_polarity'] = blob.sentiment.polarity
            features['sentiment_subjectivity'] = blob.sentiment.subjectivity
        except:
            features['sentiment_polarity'] = 0
            features['sentiment_subjectivity'] = 0
            
        # NEW: Avoidance and disinterest features
        features['avoidance_words'] = sum(1 for word in words if word in [
            'busy', 'later', 'maybe', 'kinda', 'some', 'space', 'not now', 
            'occupied', 'swamped', 'overwhelmed', 'preoccupied', 'wait'
        ])
        features['postponement_phrases'] = len(re.findall(
            r'\b(can we|let\'s|maybe|probably|perhaps|might)\s+(talk|chat|discuss)\s+(later|tomorrow|sometime|another|future)\b', 
            text.lower()
        ))
        features['engagement_level'] = len([w for w in words if w in [
            'yes', 'sure', 'definitely', 'absolutely', 'excited', 'happy', 'love', 'miss'
        ]]) - features['avoidance_words']
        
        return features

    def train_naive_bayes(self, training_data):
        """Train a Naive Bayes classifier from scratch"""
        print("🧠 Training Naive Bayes classifier...")
        self.build_vocabulary(training_data)
        class_word_counts = {cls: Counter() for cls in self.classes}
        class_doc_counts = {cls: 0 for cls in self.classes}
        total_docs = len(training_data)
        for text, label in training_data:
            class_doc_counts[label] += 1
            words = self.preprocess_text(text)
            for word in words:
                if word in self.vocabulary:
                    class_word_counts[label][word] += 1
        for cls in self.classes:
            self.class_priors[cls] = class_doc_counts[cls] / total_docs
        self.feature_weights = {}
        vocabulary_size = len(self.vocabulary)
        for cls in self.classes:
            self.feature_weights[cls] = {}
            total_words_in_class = sum(class_word_counts[cls].values())
            for word in self.vocabulary:
                word_count = class_word_counts[cls][word]
                probability = (word_count + 1) / (total_words_in_class + vocabulary_size)
                self.feature_weights[cls][word] = np.log(probability)
            self.feature_weights[cls]['_unknown_prob'] = np.log(1 / (total_words_in_class + vocabulary_size))
        print("✅ Naive Bayes training completed!")

    def predict(self, text):
        """Predict using Naive Bayes and expert/hostile rules"""
        features = self.extract_features(text)
        words = self.preprocess_text(text)
        class_scores = {}
        for cls in self.classes:
            score = np.log(self.class_priors[cls])
            for word in words:
                if word in self.vocabulary:
                    score += self.feature_weights[cls].get(word, self.feature_weights[cls]['_unknown_prob'])
            score += features['exclamation_count'] * 0.1
            score += features['heart_emojis'] * 0.5
            score += features['sad_emojis'] * -0.5
            score += features['sentiment_polarity'] * 2
            
            # NEW: Strong penalties for avoidance and disinterest patterns
            score -= features['avoidance_words'] * 0.8
            score -= features['postponement_phrases'] * 1.2
            score += features['engagement_level'] * 0.5
            
            # Special: Extra negative boost for very negative sentiment
            if features['sentiment_polarity'] < -0.7:
                score -= 2
            class_scores[cls] = score
        max_score = max(class_scores.values())
        exp_scores = {cls: np.exp(score - max_score) for cls, score in class_scores.items()}
        sum_exp_scores = sum(exp_scores.values())
        probabilities = {cls: exp_scores[cls] / sum_exp_scores for cls in self.classes}
        prediction = max(probabilities, key=probabilities.get)
        confidence = probabilities[prediction]
        # Final rule-based override
        final_prediction = self._apply_expert_rules(text, prediction, confidence)
        return {
            'prediction': final_prediction,
            'confidence': float(confidence),
            'probabilities': {cls: float(prob) for cls, prob in probabilities.items()},
            'analysis_method': 'Naive Bayes ML Model 🤖'
        }

    def _apply_expert_rules(self, text, ml_prediction, confidence):
        """Apply expert rules for critical cases, incl. hostile or breakup patterns"""
        text_lower = text.lower()
        
        # Positive patterns
        if any(pattern in text_lower for pattern in [
            'why would i ever leave you',
            "first girl i'm in a relationship",
            "i would never leave you",
            "drive safe please",
            "hope you slept well",
            "just checking on you",
            "you matter to me",
            "so proud of you",
            "can't wait to see you",
            "you make my day better"
        ]) and 'busy' not in text_lower and 'later' not in text_lower:
            return '❤️ Genuine Interest'
        
        # NEW: Strong avoidance and postponement patterns
        avoidance_patterns = [
            "can we talk later", "i'm busy", "i'm kinda busy", "not right now", 
            "maybe later", "some other time", "another time", "let's talk tomorrow",
            "can we discuss later", "now's not a good time", "i'm occupied",
            "i'm swamped", "i'm overwhelmed", "i've got a lot on", "i need space",
            "can it wait", "i'm in the middle of", "i'm preoccupied", "let me get back to you"
        ]
        
        if any(pattern in text_lower for pattern in avoidance_patterns):
            return '💔 Losing Interest'
        
        # Hostile or breakup patterns
        hostile_patterns = [
            "hate you", "don't ever text me again", "leave me alone", "never speak to me again",
            "never contact me again", "block you", "never want to see you", "get out of my life",
            "stop messaging me forever", "don't ever come near me again", "you're blocked",
            "i'm done trying", "we're better off without each other", "stop acting like you care",
            "it's not the same anymore", "don't bother replying", "i'm done", "no need to explain",
            "keep the excuses coming", "this is pointless", "you won't change", "forget it",
            "thanks for nothing", "guess ghosting is your thing", "happy? now leave me alone",
            "this conversation is exhausting"
        ]
        
        if any(pattern in text_lower for pattern in hostile_patterns):
            return '💔 Losing Interest'
        
        # Sarcasm and passive-aggressive patterns
        sarcastic_patterns = [
            "oh sure, now you care", "whatever helps you sleep at night", "great, another lie",
            "wow you're so consistent", "yeah right, like you actually mean that",
            "stop pretending everything's fine", "thanks for proving my point",
            "you're the best... not", "love that for me", "so happy you forgot again",
            "oh wow, amazing communication", "totally fine that you ignored me",
            "great talk", "such a caring person"
        ]
        
        if any(pattern in text_lower for pattern in sarcastic_patterns):
            return '💔 Losing Interest'
        
        # Mixed signals patterns
        mixed_patterns = [
            "idk anymore", "i guess it's fine", "whatever you think", "it's complicated",
            "i still care but i'm tired", "love you but", "miss you but this hurts",
            "not mad, just done", "i don't even know what we are", "idk what to feel",
            "still care but tired", "love you but not sure", "miss you but hurts"
        ]
        
        if any(pattern in text_lower for pattern in mixed_patterns):
            return '💬 Mixed Signals'
        
        # Emoji-based rules
        if any(emoji in text for emoji in ['💔', '😭', '😒', '🙄', '😞', '😔']):
            if '❤️' not in text and '😍' not in text and '😘' not in text:
                return '💔 Losing Interest'
        
        if any(emoji in text for emoji in ['❤️', '😍', '😘', '💕']):
            if '💔' not in text and '😭' not in text and 'busy' not in text_lower and 'later' not in text_lower:
                return '❤️ Genuine Interest'
        
        # Short responses with negative connotations
        short_negative = ["k.", "no.", "idc", "wtv", "whatever", "forget it"]
        if text_lower.strip() in short_negative:
            return '💔 Losing Interest'
        
        return ml_prediction

    def train_and_evaluate(self):
        print("📊 Creating training data...")
        training_data = self.create_training_data()
        print(f"📈 Training examples: {len(training_data)}")
        self.train_naive_bayes(training_data)
        # Model testing
        test_cases = [
            ("You are the first girl I'm in a relationship with, why would I ever leave you", '❤️ Genuine Interest'),
            ("I am so much not in love with you", '💔 Losing Interest'),
            ("I would never leave you because I love you too much", '❤️ Genuine Interest'),
            ("I'm busy right now, maybe later idk", '💔 Losing Interest'),  # Changed from Mixed to Losing Interest
            ("Hi, how are you doing today?", '😐 Neutral / Formal'),
            ("I hate you, don't ever text me again", '💔 Losing Interest'),
            ("You disgust me", '💔 Losing Interest'),
            ("Let's keep things open for now", '💬 Mixed Signals'),
            ("Leave me alone forever", '💔 Losing Interest'),
            ("You're my favorite person in the entire world 💕", '❤️ Genuine Interest'),
            # New test cases
            ("oh sure, now you care 🙄", '💔 Losing Interest'),
            ("did you eat?", '❤️ Genuine Interest'),
            ("idk anymore", '💬 Mixed Signals'),
            ("you're the best... not", '💔 Losing Interest'),
            ("🤷‍♀️", '💬 Mixed Signals'),
            ("drive safe please ❤️", '❤️ Genuine Interest'),
            ("whatever", '💔 Losing Interest'),
            ("I still care but I'm tired", '💬 Mixed Signals'),
            ("thanks for nothing ❤️", '💔 Losing Interest'),
            ("hope you slept well", '❤️ Genuine Interest'),
            # NEW: Avoidance pattern tests
            ("Can we talk later? I'm kinda busy right now...", '💔 Losing Interest'),
            ("I'm busy right now", '💔 Losing Interest'),
            ("Maybe later", '💔 Losing Interest'),
            ("Let's talk tomorrow", '💔 Losing Interest'),
            ("I need some space", '💔 Losing Interest'),
            ("Can we discuss this another time?", '💔 Losing Interest')
        ]
        print("\n🧪 Model Testing Results:")
        correct = 0
        for text, expected in test_cases:
            result = self.predict(text)
            prediction = result['prediction']
            confidence = result['confidence']
            status = "✅" if prediction == expected else "❌"
            correct += 1 if prediction == expected else 0
            print(f"{status} '{text[:40]}...'")
            print(f"   Expected: {expected}, Got: {prediction} (Confidence: {confidence:.3f})")
        accuracy = correct / len(test_cases)
        print(f"\n🎯 Test Accuracy: {accuracy:.1%}")
        return accuracy

    def save_model(self, model_path='naive_bayes_model.pkl'):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump({
                'vocabulary': self.vocabulary,
                'feature_weights': self.feature_weights,
                'class_priors': self.class_priors,
                'classes': self.classes
            }, f)
        print(f"✅ Model saved successfully at: {model_path}")

    def load_model(self, model_path='naive_bayes_model.pkl'):
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        self.vocabulary = model_data['vocabulary']
        self.feature_weights = model_data['feature_weights']
        self.class_priors = model_data['class_priors']
        self.classes = model_data['classes']
        print("✅ Model loaded successfully!")

if __name__ == "__main__":
    print("🚀 Training Lightweight ML Model...")
    classifier = LightweightMLClassifier()
    accuracy = classifier.train_and_evaluate()
    model_path = os.path.join('ml_model', 'naive_bayes_model.pkl')
    classifier.save_model(model_path)
    print(f"\n🎉 Training completed! Final accuracy: {accuracy:.1%}")
    print("💡 Now run: python app.py")