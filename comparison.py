import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

class MLSpellCorrectionComparison:
    def __init__(self, vocab, word_probs, bigram_counts, first_word_counts):
        self.vocab = vocab
        self.word_probs = word_probs
        self.bigram_counts = bigram_counts
        self.first_word_counts = first_word_counts
    
    def extract_features(self, original_word, candidate, prev_word=None, next_word=None):
        """Extract features for ML models"""
        features = []
        
        # 1. Edit distance features
        edit_dist = self.calculate_edit_distance(original_word, candidate)
        features.append(edit_dist)
        features.append(1/max(edit_dist, 1))  # Inverse edit distance
        
        # 2. Length features
        features.append(len(candidate))
        features.append(abs(len(original_word) - len(candidate)))
        
        # 3. Character overlap features
        common_chars = set(original_word) & set(candidate)
        features.append(len(common_chars))
        features.append(len(common_chars) / max(len(set(candidate)), 1))
        
        # 4. Word frequency features
        features.append(self.word_probs.get(candidate, 0))
        features.append(np.log(self.word_probs.get(candidate, 1e-10)))
        
        # 5. Context features (bigram probabilities)
        prev_bigram_prob = 0
        next_bigram_prob = 0
        
        if prev_word:
            prev_total = self.first_word_counts.get(prev_word, 0)
            prev_specific = self.bigram_counts.get((prev_word, candidate), 0)
            if prev_total > 0:
                prev_bigram_prob = prev_specific / prev_total
        
        if next_word:
            candidate_total = self.first_word_counts.get(candidate, 0)
            next_specific = self.bigram_counts.get((candidate, next_word), 0)
            if candidate_total > 0:
                next_bigram_prob = next_specific / candidate_total
        
        features.append(prev_bigram_prob)
        features.append(next_bigram_prob)
        features.append(np.log(prev_bigram_prob + 1e-10))
        features.append(np.log(next_bigram_prob + 1e-10))
        
        # 6. Position features (first/last character match)
        features.append(1 if original_word and candidate and original_word[0] == candidate[0] else 0)
        features.append(1 if original_word and candidate and original_word[-1] == candidate[-1] else 0)
        
        return features
    
    def calculate_edit_distance(self, word1, word2):
        """Calculate edit distance between two words"""
        if len(word1) < len(word2):
            return self.calculate_edit_distance(word2, word1)
        
        if len(word2) == 0:
            return len(word1)
        
        previous_row = list(range(len(word2) + 1))
        for i, c1 in enumerate(word1):
            current_row = [i + 1]
            for j, c2 in enumerate(word2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def create_training_data(self, test_cases):
        """Create training data from test cases
        test_cases: list of (original_word, correct_word, candidates, context)
        """
        X, y = [], []
        
        for original, correct, candidates, context in test_cases:
            prev_word, next_word = context if context else (None, None)
            
            for candidate in candidates:
                features = self.extract_features(original, candidate, prev_word, next_word)
                X.append(features)
                y.append(1 if candidate == correct else 0)  # Binary: is this the correct word?
        
        return np.array(X), np.array(y)
    
    def compare_algorithms(self, test_cases):
        """Compare different ML algorithms"""
        # Create training data
        X, y = self.create_training_data(test_cases)
        
        if len(X) == 0:
            return "No training data available"
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # Initialize models
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Current N-gram Model': 'statistical'  # Our current approach
        }
        
        results = {}
        
        for name, model in models.items():
            if name == 'Current N-gram Model':
                # Test our current statistical approach
                accuracy = self.test_ngram_accuracy(test_cases)
                results[name] = {
                    'accuracy': accuracy,
                    'approach': 'Statistical Language Model',
                    'pros': ['Fast inference', 'No training required', 'Interpretable'],
                    'cons': ['Limited features', 'Rule-based candidate generation']
                }
            else:
                # Train and test sklearn models
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                
                results[name] = {
                    'accuracy': accuracy,
                    'approach': 'Supervised Machine Learning',
                    'pros': self.get_model_pros(name),
                    'cons': self.get_model_cons(name)
                }
        
        return results
    
    def test_ngram_accuracy(self, test_cases):
        """Test accuracy of current n-gram approach"""
        correct_predictions = 0
        total_cases = 0
        
        for original, correct, candidates, context in test_cases:
            prev_word, next_word = context if context else (None, None)
            
            # Use our current algorithm to pick the best candidate
            best_candidate = self.correct_word_with_ngram(original, candidates, prev_word, next_word)
            
            if best_candidate == correct:
                correct_predictions += 1
            total_cases += 1
        
        return correct_predictions / total_cases if total_cases > 0 else 0
    
    def correct_word_with_ngram(self, word, candidates, prev_word, next_word):
        """Apply our current n-gram correction logic"""
        if not candidates:
            return word
        
        best_word = word
        best_score = -float('inf')
        vocab_size = len(self.vocab)
        
        for candidate in candidates:
            # Unigram probability
            log_word_prob = np.log(self.word_probs.get(candidate, 1e-10))
            
            # Context probability
            log_context_prob = 0.0
            
            if prev_word:
                prev_total = self.first_word_counts.get(prev_word, 0)
                prev_specific = self.bigram_counts.get((prev_word, candidate), 0)
                prev_bigram_prob = (prev_specific + 1) / (prev_total + vocab_size)
                log_context_prob += np.log(prev_bigram_prob)
            
            if next_word:
                candidate_total = self.first_word_counts.get(candidate, 0)
                next_specific = self.bigram_counts.get((candidate, next_word), 0)
                next_bigram_prob = (next_specific + 1) / (candidate_total + vocab_size)
                log_context_prob += np.log(next_bigram_prob)
            
            # Weighted combination
            total_score = 0.4 * log_word_prob + 0.6 * log_context_prob
            
            if total_score > best_score:
                best_score = total_score
                best_word = candidate
        
        return best_word
    
    def get_model_pros(self, model_name):
        pros_dict = {
            'Random Forest': ['Handles non-linear relationships', 'Feature importance', 'Robust to overfitting'],
            'Logistic Regression': ['Fast training', 'Probabilistic output', 'Simple interpretation'],
            'Decision Tree': ['Highly interpretable', 'Handles mixed data types', 'No assumptions about data distribution']
        }
        return pros_dict.get(model_name, [])
    
    def get_model_cons(self, model_name):
        cons_dict = {
            'Random Forest': ['Less interpretable', 'Can overfit with small datasets', 'Memory intensive'],
            'Logistic Regression': ['Assumes linear relationship', 'Sensitive to outliers', 'Requires feature scaling'],
            'Decision Tree': ['Prone to overfitting', 'Unstable (small data changes affect tree)', 'Biased toward features with more levels']
        }
        return cons_dict.get(model_name, [])

# Example usage and test cases
def create_test_cases():
    """Create test cases for comparison"""
    return [
        # (original_word, correct_word, candidates, (prev_word, next_word))
        ('teh', 'the', ['the', 'tea', 'ten'], ('i', 'saw')),
        ('wnt', 'want', ['want', 'went', 'wont'], ('i', 'to')),
        ('gret', 'great', ['great', 'greet', 'get'], ('a', 'idea')),
        ('quik', 'quick', ['quick', 'quit', 'quack'], ('the', 'brown')),
        ('lasy', 'lazy', ['lazy', 'last', 'easy'], ('the', 'dog')),
        # Add more test cases...
    ]

# Function to generate comparison report
def generate_algorithm_comparison_report(vocab, word_probs, bigram_counts, first_word_counts):
    """Generate a comprehensive comparison report"""
    
    comparator = MLSpellCorrectionComparison(vocab, word_probs, bigram_counts, first_word_counts)
    test_cases = create_test_cases()
    
    results = comparator.compare_algorithms(test_cases)
    
    print("=" * 60)
    print("SPELL CORRECTION ALGORITHM COMPARISON REPORT")
    print("=" * 60)
    
    for algorithm, metrics in results.items():
        print(f"\n{algorithm}:")
        print(f"  Accuracy: {metrics['accuracy']:.2%}")
        print(f"  Approach: {metrics['approach']}")
        print(f"  Pros: {', '.join(metrics['pros'])}")
        print(f"  Cons: {', '.join(metrics['cons'])}")
    
    print("\n" + "=" * 60)
    print("ALGORITHM SELECTION JUSTIFICATION:")
    print("=" * 60)
    
    # Find best performing algorithm
    best_algo = max(results.items(), key=lambda x: x[1]['accuracy'])
    
    print(f"\nChosen Algorithm: {best_algo[0]}")
    print(f"Reason: Achieved highest accuracy of {best_algo[1]['accuracy']:.2%}")
    
    print("\nWhy other algorithms were not chosen:")
    for algo, metrics in results.items():
        if algo != best_algo[0]:
            print(f"  {algo}: {metrics['accuracy']:.2%} accuracy - {', '.join(metrics['cons'][:2])}")
    
    return results

# For your documentation, you can also add this analysis
def why_statistical_over_ml():
    """Explain why statistical approach might be better for spell correction"""
    return """
    WHY STATISTICAL N-GRAM MODEL IS OFTEN BETTER FOR SPELL CORRECTION:
    
    1. DOMAIN APPROPRIATENESS:
       - Spell correction is fundamentally about language patterns
       - N-grams capture language structure naturally
       - Edit distance reflects how humans actually make typos
    
    2. TRAINING DATA REQUIREMENTS:
       - ML models need labeled (incorrect, correct) pairs
       - Statistical models work with any text corpus
       - Much easier to get large amounts of training data
    
    3. INTERPRETABILITY:
       - Clear why a correction was chosen (frequency + context)
       - Easy to debug and tune parameters
       - Transparent decision process
    
    4. COMPUTATIONAL EFFICIENCY:
       - Fast inference (no model prediction needed)
       - Low memory footprint
       - Scales well with vocabulary size
    
    5. GENERALIZATION:
       - Works across different domains without retraining
       - Adapts to new vocabulary automatically
       - Less prone to overfitting
    """
if __name__ == "__main__":
    # Minimal dummy data for demonstration
    vocab = {'the', 'tea', 'ten', 'want', 'went', 'wont', 'great', 'greet', 'get', 'quick', 'quit', 'quack', 'lazy', 'last', 'easy', 'i', 'saw', 'to', 'a', 'idea', 'brown', 'dog'}
    word_probs = {w: 1/(i+2) for i, w in enumerate(vocab)}
    bigram_counts = {('i', 'the'): 5, ('the', 'dog'): 10, ('the', 'brown'): 7, ('a', 'idea'): 3, ('i', 'want'): 8, ('want', 'to'): 6, ('quick', 'brown'): 4, ('lazy', 'dog'): 5}
    first_word_counts = {w: 10 for w in vocab}

    generate_algorithm_comparison_report(vocab, word_probs, bigram_counts, first_word_counts)