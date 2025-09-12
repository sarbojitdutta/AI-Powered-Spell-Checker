# import string
# import re
# import numpy as np
# from collections import Counter
# import streamlit as st
# import math

# # --- Configuration for Scoring (New) ---
# # You can tune these weights
# UNIGRAM_WEIGHT = 0.4 # How much the individual word's frequency contributes
# BIGRAM_WEIGHT = 0.6  # How much the context (bigrams) contributes
# # Note: UNIGRAM_WEIGHT + BIGRAM_WEIGHT doesn't strictly have to be 1,
# # but it helps in conceptualizing their relative importance.

# # Smoothing constant for bigrams.
# # A smaller value (e.g., 1 or a small integer) makes smoothing less aggressive
# # compared to len(vocab), allowing more influence from actual bigram counts.
# BIGRAM_SMOOTHING_ALPHA = 1 
# # --- End Configuration ---

# # Load and process corpus
# def read_corpus(filename):
#     with open(filename, 'r', encoding='utf-8') as file:
#         text = file.read().lower()
#         words = re.findall(r'\w+', text)
#     return words

# # Build language model
# def build_language_model(corpus):
#     # Word frequencies
#     word_counts = Counter(corpus)
#     total_words = sum(word_counts.values())
#     word_probs = {word: count/total_words for word, count in word_counts.items()}
    
#     # Bigram frequencies for context
#     bigrams = [(corpus[i], corpus[i+1]) for i in range(len(corpus)-1)]
#     bigram_counts = Counter(bigrams)
    
#     # Pre-calculate counts for denominators in bigram probabilities
#     # This helps in efficient calculation of P(word2 | word1)
#     first_word_counts = Counter(w1 for w1, w2 in bigrams)
    
#     return word_probs, bigram_counts, first_word_counts, set(corpus)

# # Edit distance functions (same as before but optimized)
# def get_edits(word):
#     letters = string.ascii_lowercase
#     splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    
#     deletes = [L + R[1:] for L, R in splits if R]
#     transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
#     replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
#     inserts = [L + c + R for L, R in splits for c in letters]
    
#     return set(deletes + transposes + replaces + inserts)

# def get_edits2(word):
#     return set(e2 for e1 in get_edits(word) for e2 in get_edits(e1))

# # Get word suggestions
# def get_word_suggestions(word, vocab, word_probs, bigram_counts, first_word_counts, max_suggestions=5):
#     """Get ranked suggestions for a misspelled word"""
#     if word in vocab:
#         return []
    
#     # Get candidates
#     candidates = get_edits(word) & vocab
#     if not candidates:
#         candidates = get_edits2(word) & vocab
#     if not candidates:
#         return []
    
#     suggestions = []
#     vocab_size = len(vocab)
    
#     for candidate in candidates:
#         # Base word probability (Unigram)
#         log_word_prob = math.log(word_probs.get(candidate, 1e-10))
#         suggestions.append((candidate, log_word_prob))
    
#     # Sort by probability and return top suggestions
#     suggestions.sort(key=lambda x: x[1], reverse=True)
#     return [word for word, _ in suggestions[:max_suggestions]]

# # Check if word is misspelled
# def is_misspelled(word, vocab):
#     """Check if a word is misspelled (not in vocabulary)"""
#     return word.lower() not in vocab and word.isalpha()

# # Get all misspelled words with their positions
# def get_misspelled_words(text, vocab, word_probs, bigram_counts, first_word_counts):
#     """Get all misspelled words with their suggestions"""
#     words = re.findall(r'\b\w+\b', text)
#     misspelled_data = {}
    
#     for word in words:
#         word_lower = word.lower()
#         if is_misspelled(word_lower, vocab):
#             suggestions = get_word_suggestions(word_lower, vocab, word_probs, bigram_counts, first_word_counts)
#             if suggestions:
#                 misspelled_data[word] = suggestions
    
#     return misspelled_data

# # Initialize the model
# @st.cache_data
# def load_model():
#     try:
#         # Try to load a corpus file - you can download 'big.txt' from norvig.com
#         corpus = read_corpus('big.txt')
#         word_probs, bigram_counts, first_word_counts, vocab = build_language_model(corpus) 
#         return word_probs, bigram_counts, first_word_counts, vocab
#     except FileNotFoundError:
#         st.error("Please download 'big.txt' corpus file from http://norvig.com/big.txt")
#         return None, None, None, None

# def create_grammarly_style_editor(text, misspelled_data):
#     """Create a Grammarly-style editor with inline spell checking"""
#     if not text.strip():
#         return ""
    
#     # Generate unique IDs for each misspelled word instance
#     word_id_counter = {}
    
#     css_and_js = """
#     <style>
#     .grammarly-editor {
#         font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif;
#         font-size: 16px;
#         line-height: 1.6;
#         padding: 15px;
#         border: 2px solid #e1e5e9;
#         border-radius: 8px;
#         background-color: white;
#         min-height: 200px;
#         width: 100%;
#         outline: none;
#         white-space: pre-wrap;
#         word-wrap: break-word;
#         position: relative;
#         overflow-wrap: break-word;
#     }
    
#     .grammarly-editor:focus {
#         border-color: #007bff;
#         box-shadow: 0 0 0 3px rgba(0, 123, 255, 0.1);
#     }
    
#     .misspelled {
#         background-image: linear-gradient(45deg, transparent 40%, #dc3545 40%, #dc3545 60%, transparent 60%),
#                           linear-gradient(-45deg, transparent 40%, #dc3545 40%, #dc3545 60%, transparent 60%);
#         background-size: 4px 4px;
#         background-position: 0 100%, 2px 100%;
#         background-repeat: repeat-x;
#         cursor: pointer;
#         position: relative;
#         display: inline;
#         color: #333;
#         border-radius: 2px;
#         padding: 1px 0;
#     }
    
#     .misspelled:hover {
#         background-color: rgba(220, 53, 69, 0.1);
#     }
    
#     .suggestion-popup {
#         position: absolute;
#         background-color: white;
#         color: black;
#         padding: 8px 0;
#         border-radius: 8px;
#         border: 1px solid #dee2e6;
#         font-size: 14px;
#         white-space: nowrap;
#         z-index: 1000;
#         box-shadow: 0 8px 25px rgba(0,0,0,0.15);
#         opacity: 0;
#         visibility: hidden;
#         transition: all 0.2s ease-in-out;
#         transform: translateY(-5px);
#         min-width: 120px;
#         max-width: 250px;
#         white-space: normal;
#     }
    
#     .misspelled:hover .suggestion-popup {
#         opacity: 1;
#         visibility: visible;
#         transform: translateY(0);
#     }
    
#     .suggestion-item {
#         background-color: transparent;
#         color: #333;
#         padding: 8px 16px;
#         margin: 0;
#         border: none;
#         cursor: pointer;
#         display: block;
#         width: 100%;
#         text-align: left;
#         font-size: 14px;
#         transition: all 0.2s ease;
#         font-weight: 500;
#         border-radius: 0;
#     }
    
#     .suggestion-item:hover {
#         background-color: #007bff;
#         color: white;
#     }
    
#     .suggestion-item:first-child {
#         border-radius: 7px 7px 0 0;
#     }
    
#     .suggestion-item:last-child {
#         border-radius: 0 0 7px 7px;
#     }
    
#     .suggestion-item:only-child {
#         border-radius: 7px;
#     }
    
#     .popup-header {
#         padding: 8px 16px;
#         background-color: #f8f9fa;
#         border-bottom: 1px solid #dee2e6;
#         font-size: 12px;
#         color: #6c757d;
#         font-weight: 600;
#         text-transform: uppercase;
#         letter-spacing: 0.5px;
#     }
    
#     .success-message {
#         position: fixed;
#         top: 20px;
#         right: 20px;
#         background: #28a745;
#         color: white;
#         padding: 12px 18px;
#         border-radius: 8px;
#         font-size: 14px;
#         z-index: 10000;
#         box-shadow: 0 4px 15px rgba(40, 167, 69, 0.3);
#         animation: slideInRight 0.3s ease-out;
#         font-weight: 500;
#     }
    
#     @keyframes slideInRight {
#         from { 
#             transform: translateX(100%); 
#             opacity: 0; 
#         }
#         to { 
#             transform: translateX(0); 
#             opacity: 1; 
#         }
#     }
    
#     @keyframes slideOutRight {
#         from { 
#             transform: translateX(0); 
#             opacity: 1; 
#         }
#         to { 
#             transform: translateX(100%); 
#             opacity: 0; 
#         }
#     }
#     </style>
    
#     <script>
#     function replaceWord(element, newWord, originalWord) {
#         // Replace the word content
#         element.innerHTML = newWord;
#         element.classList.remove('misspelled');
#         element.style.background = 'none';
#         element.style.cursor = 'text';
        
#         // Show success feedback
#         showReplaceSuccess(originalWord, newWord);
        
#         // Update the underlying text area (if we could access it)
#         updateStreamlitTextArea(element);
#     }
    
#     function updateStreamlitTextArea(changedElement) {
#         // Get the full text content from the editor
#         const editor = document.querySelector('.grammarly-editor');
#         const newText = editor.textContent;
        
#         // Try to update Streamlit text area (this is a simplified approach)
#         // In a real implementation, you'd need to communicate back to Streamlit
#         console.log('Updated text:', newText);
#     }
    
#     function showReplaceSuccess(original, replacement) {
#         // Remove any existing success message
#         const existing = document.querySelector('.success-message');
#         if (existing) {
#             existing.remove();
#         }
        
#         // Create and show a new success message
#         const message = document.createElement('div');
#         message.className = 'success-message';
#         message.textContent = `"${original}" → "${replacement}"`;
#         document.body.appendChild(message);
        
#         setTimeout(() => {
#             message.style.animation = 'slideOutRight 0.3s ease-in';
#             setTimeout(() => {
#                 if (message.parentNode) {
#                     message.remove();
#                 }
#             }, 300);
#         }, 2500);
#     }
    
#     function positionPopup(popup, parentElement) {
#         const rect = parentElement.getBoundingClientRect();
#         const popupRect = popup.getBoundingClientRect();
#         const viewportHeight = window.innerHeight;
#         const viewportWidth = window.innerWidth;
        
#         // Default position below the word
#         popup.style.top = '100%';
#         popup.style.left = '50%';
#         popup.style.transform = 'translateX(-50%)';
#         popup.style.marginTop = '5px';
        
#         // Check if popup would go off-screen and adjust
#         if (rect.bottom + popupRect.height + 10 > viewportHeight) {
#             // Position above if no space below
#             popup.style.top = 'auto';
#             popup.style.bottom = '100%';
#             popup.style.marginTop = '0';
#             popup.style.marginBottom = '5px';
#         }
        
#         if (rect.left + popupRect.width / 2 > viewportWidth - 20) {
#             // Align to right if would overflow
#             popup.style.left = 'auto';
#             popup.style.right = '0';
#             popup.style.transform = 'none';
#         } else if (rect.left - popupRect.width / 2 < 20) {
#             // Align to left if would underflow
#             popup.style.left = '0';
#             popup.style.transform = 'none';
#         }
#     }
    
#     document.addEventListener('DOMContentLoaded', function() {
#         const misspelledWords = document.querySelectorAll('.misspelled');
        
#         misspelledWords.forEach(function(word) {
#             const popup = word.querySelector('.suggestion-popup');
#             if (popup) {
#                 // Position popup on hover
#                 word.addEventListener('mouseenter', function() {
#                     setTimeout(() => positionPopup(popup, word), 10);
#                 });
                
#                 // Handle suggestion clicks
#                 const suggestions = popup.querySelectorAll('.suggestion-item');
#                 suggestions.forEach(function(suggestion) {
#                     suggestion.addEventListener('click', function(e) {
#                         e.preventDefault();
#                         e.stopPropagation();
                        
#                         const newWord = suggestion.textContent.trim();
#                         const originalWord = word.childNodes[0].textContent.trim();
                        
#                         // Hide popup immediately
#                         popup.style.opacity = '0';
#                         popup.style.visibility = 'hidden';
                        
#                         // Replace the word
#                         setTimeout(() => replaceWord(word, newWord, originalWord), 100);
#                     });
#                 });
#             }
#         });
#     });
#     </script>
#     """
    
#     # Process text and highlight misspelled words
#     words = re.split(r'(\s+)', text)
#     html_parts = []
    
#     for part in words:
#         if part.strip() and re.match(r'\w+', part):
#             word = part.strip()
#             if word in misspelled_data:
#                 if word not in word_id_counter:
#                     word_id_counter[word] = 0
#                 word_id_counter[word] += 1
#                 unique_id = f"{word}_{word_id_counter[word]}"
                
#                 suggestions = misspelled_data[word][:4]  # Limit to 4 suggestions for cleaner UI
#                 suggestions_html = ''.join([f'<div class="suggestion-item">{s}</div>' for s in suggestions])
                
#                 html_parts.append(
#                     f'<span class="misspelled" id="{unique_id}">{part}'
#                     f'<div class="suggestion-popup">'
#                     f'<div class="popup-header">Suggestions</div>'
#                     f'{suggestions_html}'
#                     f'</div>'
#                     f'</span>'
#                 )
#             else:
#                 html_parts.append(part)
#         else:
#             html_parts.append(part)
    
#     html_content = ''.join(html_parts)
    
#     return f"""
#     {css_and_js}
#     <div class="grammarly-editor">
#         {html_content}
#     </div>
#     """

# # Streamlit UI
# st.title("📝 AI Spell Checker with Inline Corrections")
# st.write("Type your text below and see misspelled words highlighted with red underlines. Hover over them to see suggestions and click to replace!")

# # Load model
# word_probs, bigram_counts, first_word_counts, vocab = load_model()

# if word_probs is not None:
#     # Initialize session state for text
#     if 'text_content' not in st.session_state:
#         st.session_state.text_content = ""
    
#     # Example sentences
#     st.subheader("📋 Try these examples:")
#     examples = [
#         "I havve a gret idee for tomorow",
#         "The quik brown fox jumps over the lasy dog",
#         "Ths is a vrey importnt mesage",
#         "I wnt to the stor yestrday",
#         "Plese hlp me wit ths problm",
#         "i was wkling on the rood"
#     ]
    
#     # Create columns for example buttons
#     cols = st.columns(2)
#     for i, example in enumerate(examples):
#         col = cols[i % 2]
#         with col:
#             if st.button(f"📝 {example[:30]}{'...' if len(example) > 30 else ''}", key=f"example_{i}"):
#                 st.session_state.text_content = example
#                 st.rerun()
    
#     # Main text input with spell checking overlay
#     text_input = st.text_area(
#         "Enter your text:",
#         value=st.session_state.text_content,
#         height=200,
#         placeholder="Type your text here and see real-time spell checking...",
#         key="main_text_input"
#     )
    
#     # Update session state
#     if text_input != st.session_state.text_content:
#         st.session_state.text_content = text_input
    
#     # Real-time spell checking with Grammarly-style overlay
#     if text_input.strip():
#         # Get misspelled words and their suggestions
#         misspelled_data = get_misspelled_words(text_input, vocab, word_probs, bigram_counts, first_word_counts)
        
#         # Show statistics
#         col1, col2, col3 = st.columns(3)
#         with col1:
#             st.metric("Words checked", len(re.findall(r'\b\w+\b', text_input)))
#         with col2:
#             st.metric("Misspelled words", len(misspelled_data))
#         with col3:
#             if misspelled_data:
#                 accuracy = round((1 - len(misspelled_data) / max(1, len(re.findall(r'\b\w+\b', text_input)))) * 100, 1)
#                 st.metric("Accuracy", f"{accuracy}%")
#             else:
#                 st.metric("Accuracy", "100%")
        
#         if misspelled_data:
#             st.subheader("🔍 Interactive Spell Check:")
#             st.info("💡 Hover over red underlined words below and click suggestions to correct them instantly!")
            
#             # Display the Grammarly-style editor
#             grammarly_html = create_grammarly_style_editor(text_input, misspelled_data)
#             st.components.v1.html(grammarly_html, height=300)
            
#             # Show detailed suggestions in an expander
#             with st.expander("📋 All Suggestions", expanded=False):
#                 for word, suggestions in misspelled_data.items():
#                     st.write(f"**'{word}'** → {', '.join(suggestions[:5])}")
#         else:
#             st.success("✅ Perfect! No spelling errors found!")
            
#             # Still show the text in a clean format
#             clean_html = f"""
#             <style>
#             .clean-text {{
#                 font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif;
#                 font-size: 16px;
#                 line-height: 1.6;
#                 padding: 20px;
#                 border: 2px solid #28a745;
#                 border-radius: 8px;
#                 background-color: #f8fff9;
#                 color: #155724;
#                 white-space: pre-wrap;
#                 word-wrap: break-word;
#             }}
#             </style>
#             <div class="clean-text">{text_input}</div>
#             """
#             st.components.v1.html(clean_html, height=200)
#     else:
#         st.info("👆 Enter some text above to start spell checking!")

# else:
#     st.info("""
#     To use this spell checker, please:
#     1. Download the corpus file from: http://norvig.com/big.txt
#     2. Save it as 'big.txt' in the same directory as this script
#     3. Refresh the page
#     """)

# # Add footer with tips
# st.markdown("---")
# st.markdown("""
# **💡 Tips for best results:**
# - The spell checker works best with common English words
# - Proper nouns might be flagged as misspelled
# - The AI learns from a large corpus of text to suggest the most likely corrections
# - Hover and click functionality works in the interactive preview area
# """)     


































import string
import re
import numpy as np
from collections import Counter
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import math
import threading
from pathlib import Path

# --- Configuration for Scoring ---
UNIGRAM_WEIGHT = 0.4
BIGRAM_WEIGHT = 0.6
BIGRAM_SMOOTHING_ALPHA = 1

class SpellCheckerModel:
    def __init__(self):
        self.word_probs = None
        self.bigram_counts = None
        self.first_word_counts = None
        self.vocab = None
        self.model_loaded = False
    
    def read_corpus(self, filename):
        """Read and process corpus file"""
        try:
            with open(filename, 'r', encoding='utf-8') as file:
                text = file.read().lower()
                words = re.findall(r'\w+', text)
            return words
        except FileNotFoundError:
            return None
    
    def build_language_model(self, corpus):
        """Build language model from corpus"""
        # Word frequencies
        word_counts = Counter(corpus)
        total_words = sum(word_counts.values())
        word_probs = {word: count/total_words for word, count in word_counts.items()}
        
        # Bigram frequencies for context
        bigrams = [(corpus[i], corpus[i+1]) for i in range(len(corpus)-1)]
        bigram_counts = Counter(bigrams)
        
        # Pre-calculate counts for denominators in bigram probabilities
        first_word_counts = Counter(w1 for w1, w2 in bigrams)
        
        return word_probs, bigram_counts, first_word_counts, set(corpus)
    
    def load_model(self):
        """Load the spell checker model"""
        # Try to locate big.txt
        corpus_file = Path("big.txt")
        if not corpus_file.exists():
            print("Warning: 'big.txt' not found. Spell checking will not work.")
            return False

        corpus = self.read_corpus(corpus_file)
        if corpus is None:
            return False
        
        self.word_probs, self.bigram_counts, self.first_word_counts, self.vocab = self.build_language_model(corpus)
        self.model_loaded = True
        return True
    
    def get_edits(self, word):
        """Generate edit distance 1 candidates"""
        letters = string.ascii_lowercase
        splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        
        deletes = [L + R[1:] for L, R in splits if R]
        transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
        replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
        inserts = [L + c + R for L, R in splits for c in letters]
        
        return set(deletes + transposes + replaces + inserts)
    
    def get_edits2(self, word):
        """Generate edit distance 2 candidates"""
        return set(e2 for e1 in self.get_edits(word) for e2 in self.get_edits(e1))
    
    def get_word_suggestions(self, word, max_suggestions=5):
        """Get ranked suggestions for a misspelled word"""
        if not self.model_loaded or word in self.vocab:
            return []
        
        # Get candidates
        candidates = self.get_edits(word) & self.vocab
        if not candidates:
            candidates = self.get_edits2(word) & self.vocab
        if not candidates:
            return []
        
        suggestions = []
        
        for candidate in candidates:
            log_word_prob = math.log(self.word_probs.get(candidate, 1e-10))
            suggestions.append((candidate, log_word_prob))
        
        # Sort by probability and return top suggestions
        suggestions.sort(key=lambda x: x[1], reverse=True)
        return [word for word, _ in suggestions[:max_suggestions]]
    
    def is_misspelled(self, word):
        """Check if a word is misspelled"""
        if not self.model_loaded:
            return False
        return word.lower() not in self.vocab and word.isalpha()
    
    def check_text(self, text):
        """Check entire text and return misspelled words with suggestions"""
        if not self.model_loaded:
            return {}
        
        words = re.findall(r'\b\w+\b', text)
        misspelled_data = {}
        
        for word in words:
            word_lower = word.lower()
            if self.is_misspelled(word_lower):
                suggestions = self.get_word_suggestions(word_lower)
                if suggestions:
                    misspelled_data[word] = suggestions
        
        return misspelled_data

class ModernSpellChecker:
    # --- UI Constants: Dark & Funky Theme ---
    BG_COLOR = "#1e1e2e"          # Dark purple/blue
    CARD_COLOR = "#313244"        # Lighter grey/purple
    ACCENT_COLOR = "#cba6f7"       # Lavender
    ACCENT_HOVER_COLOR = "#e8a2ed"  # Lighter lavender for hover
    ACCENT_COLOR_2 = "#f5c2e7"     # Pink
    TEXT_COLOR = "#cdd6f4"        # Main text
    SUBTLE_TEXT_COLOR = "#a6adc8"  # Subtext
    ERROR_COLOR = "#f38ba8"       # Red
    SUCCESS_COLOR = "#a6e3a1"     # Green
    WARNING_COLOR = "#fab387"     # Orange

    FONT_TITLE = ("Bahnschrift", 24, "bold")
    FONT_SUBTITLE = ("Bahnschrift", 11)
    FONT_BODY_BOLD = ("Bahnschrift", 11, "bold")
    FONT_BODY = ("Bahnschrift", 10)
    FONT_TEXT_AREA = ("Cascadia Code", 12)

    def __init__(self, root):
        self.root = root
        self.model = SpellCheckerModel()
        self.setup_ui()
        self.misspelled_data = {}
        self.misspelled_tags = []
        
        # Load model in background
        self.load_model_async()
    
    def setup_ui(self):
        """Setup the dark and funky UI"""
        self.root.title("ＡＩ　Ｓｐｅｌｌ　Ｃｈｅｃｋｅｒ　－　Ｎｅｏｎ　Ｅｄｉｔｉｏｎ")
        self.root.geometry("1100x750")
        self.root.configure(bg=self.BG_COLOR)
        
        # --- Configure Funky Styling ---
        style = ttk.Style()
        style.theme_use('clam')

        # General widget styling
        style.configure('.', background=self.BG_COLOR, foreground=self.TEXT_COLOR, font=self.FONT_BODY)
        style.configure('TFrame', background=self.BG_COLOR)
        style.configure('TLabel', background=self.BG_COLOR, foreground=self.TEXT_COLOR)

        # Title and Subtitle labels
        style.configure('Title.TLabel', font=self.FONT_TITLE, foreground=self.ACCENT_COLOR_2)
        style.configure('Subtitle.TLabel', font=self.FONT_SUBTITLE, foreground=self.SUBTLE_TEXT_COLOR)

        # Buttons
        style.configure('TButton', font=self.FONT_BODY_BOLD, background=self.CARD_COLOR, foreground=self.ACCENT_COLOR,
                        borderwidth=1, relief='solid', bordercolor=self.ACCENT_COLOR)
        style.map('TButton',
                  background=[('active', self.ACCENT_HOVER_COLOR), ('!disabled', self.CARD_COLOR)],
                  foreground=[('active', self.CARD_COLOR), ('!disabled', self.ACCENT_COLOR)])

        # Progress bar
        style.configure('TProgressbar', thickness=5, background=self.ACCENT_COLOR, troughcolor=self.CARD_COLOR)

        # Treeview (for suggestions)
        style.configure('Treeview', background=self.CARD_COLOR, fieldbackground=self.CARD_COLOR,
                        foreground=self.TEXT_COLOR, rowheight=25, font=self.FONT_BODY)
        style.configure('Treeview.Heading', background=self.BG_COLOR, font=self.FONT_BODY_BOLD,
                        foreground=self.ACCENT_COLOR)
        style.map('Treeview', background=[('selected', self.ACCENT_COLOR)], foreground=[('selected', self.BG_COLOR)])

        # Scrollbar
        style.configure('Vertical.TScrollbar', background=self.BG_COLOR, bordercolor=self.BG_COLOR,
                        troughcolor=self.BG_COLOR, arrowcolor=self.ACCENT_COLOR)
        style.map('Vertical.TScrollbar', background=[('active', self.CARD_COLOR)])
        
        # Main container
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Header
        self.create_header(main_frame)
        
        # Status bar
        self.create_status_bar(main_frame)
        
        # Main content area
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill='both', expand=True, pady=(20, 0))
        
        # Left panel - Text input
        left_panel = tk.Frame(content_frame, bg=self.ACCENT_COLOR_2, bd=1, relief='solid')
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        left_panel_inner = ttk.Frame(left_panel, style='Card.TFrame')
        left_panel_inner.pack(fill='both', expand=True)
        style.configure('Card.TFrame', background=self.CARD_COLOR)
        
        self.create_text_input_panel(left_panel_inner)
        
        # Right panel - Results
        right_panel = tk.Frame(content_frame, bg=self.ACCENT_COLOR, bd=1, relief='solid')
        right_panel.pack(side='right', fill='both', padx=(10, 0))
        right_panel_inner = ttk.Frame(right_panel, style='Card.TFrame')
        right_panel_inner.pack(fill='both', expand=True)

        self.create_results_panel(right_panel_inner)
    
    def create_header(self, parent):
        """Create the header section"""
        header_frame = ttk.Frame(parent)
        header_frame.pack(fill='x', pady=(0, 10))
        
        title_label = ttk.Label(header_frame, text="<QuickQuill/>", style='Title.TLabel')
        title_label.pack(anchor='w')
        
        subtitle_label = ttk.Label(header_frame, text="Spell checking for the modern wordsmith", style='Subtitle.TLabel')
        subtitle_label.pack(anchor='w', pady=(0, 5))
    
    def create_status_bar(self, parent):
        """Create status bar"""
        self.status_frame = ttk.Frame(parent)
        self.status_frame.pack(fill='x')
        
        self.status_label = ttk.Label(self.status_frame, text="Initializing system...", font=self.FONT_BODY, foreground=self.WARNING_COLOR)
        self.status_label.pack(side='left')
        
        self.progress = ttk.Progressbar(self.status_frame, mode='indeterminate')
        self.progress.pack(side='right', fill='x', expand=True, padx=10)
        self.progress.start(10)
    
    def create_text_input_panel(self, parent):
        """Create the text input panel"""
        header_frame = ttk.Frame(parent)
        header_frame.pack(fill='x', padx=15, pady=(15, 10))
        
        input_label = ttk.Label(header_frame, text="📝 Input Matrix", font=self.FONT_BODY_BOLD, foreground=self.TEXT_COLOR)
        input_label.pack(side='left')
        
        buttons_frame = ttk.Frame(header_frame)
        buttons_frame.pack(side='right')
        
        clear_btn = ttk.Button(buttons_frame, text="🗑️ Purge", command=self.clear_text, width=8)
        clear_btn.pack(side='right', padx=(5, 0))
        
        check_btn = ttk.Button(buttons_frame, text="✓ Execute", command=self.check_spelling, width=12)
        check_btn.pack(side='right')
        
        text_frame = ttk.Frame(parent)
        text_frame.pack(fill='both', expand=True, padx=15, pady=(0, 15))
        
        self.text_area = tk.Text(text_frame, wrap='word', font=self.FONT_TEXT_AREA,
                                bg=self.CARD_COLOR, fg=self.TEXT_COLOR, relief='flat',
                                selectbackground=self.ACCENT_COLOR, selectforeground=self.BG_COLOR,
                                insertbackground=self.ACCENT_COLOR_2, # Blinking cursor color
                                padx=10, pady=10, height=15, bd=0)
        
        scrollbar = ttk.Scrollbar(text_frame, orient='vertical', command=self.text_area.yview, style='Vertical.TScrollbar')
        self.text_area.configure(yscrollcommand=scrollbar.set)
        
        self.text_area.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        self.text_area.bind('<KeyRelease>', self.on_text_change)
        self.text_area.bind('<Button-1>', self.on_click)
        
        self.create_examples_section(parent)
        self.setup_text_tags()
    
    def create_examples_section(self, parent):
        """Create examples section"""
        examples_frame = ttk.Frame(parent)
        examples_frame.pack(fill='x', padx=15, pady=(0, 15))
        
        examples_label = ttk.Label(examples_frame, text="📋 Quick Payloads:", font=self.FONT_BODY_BOLD)
        examples_label.pack(anchor='w', pady=(0, 5))
        
        examples = [
            "I havve a gret idee for tomorow",
            "The quik brown fox jumps over the lasy dog",
            "Ths is a vrey importnt mesage",
            "I wnt to the stor yestrday"
        ]
        
        examples_grid = ttk.Frame(examples_frame)
        examples_grid.pack(fill='x')
        
        for i, example in enumerate(examples):
            row = i // 2
            col = i % 2
            
            btn = ttk.Button(examples_grid, text=f"{example[:25]}...", command=lambda ex=example: self.load_example(ex), width=30)
            btn.grid(row=row, column=col, padx=2, pady=2, sticky='ew')
        
        examples_grid.columnconfigure(0, weight=1)
        examples_grid.columnconfigure(1, weight=1)
    
    def create_results_panel(self, parent):
        """Create the results panel"""
        header_frame = ttk.Frame(parent)
        header_frame.pack(fill='x', padx=15, pady=(15, 10))
        
        results_label = ttk.Label(header_frame, text="🔍 Analysis Output", font=self.FONT_BODY_BOLD)
        results_label.pack(side='left')
        
        stats_frame = ttk.Frame(parent)
        stats_frame.pack(fill='x', padx=15, pady=(0, 15))
        
        self.create_stats_widgets(stats_frame)
        
        suggestions_frame = ttk.Frame(parent)
        suggestions_frame.pack(fill='both', expand=True, padx=15, pady=(0, 15))
        
        suggestions_label = ttk.Label(suggestions_frame, text="💡 Correction Protocols", font=self.FONT_BODY_BOLD)
        suggestions_label.pack(anchor='w', pady=(0, 5))
        
        self.suggestions_frame_inner = ttk.Frame(suggestions_frame)
        self.suggestions_frame_inner.pack(fill='both', expand=True)
        
        self.suggestions_tree = ttk.Treeview(self.suggestions_frame_inner, columns=('suggestions',), show='tree headings')
        self.suggestions_tree.heading('#0', text='Anomaly', anchor='w')
        self.suggestions_tree.heading('suggestions', text='Suggestions', anchor='w')
        self.suggestions_tree.column('#0', width=120, minwidth=100, stretch=tk.NO)
        self.suggestions_tree.column('suggestions', width=200, minwidth=150)
        
        suggestions_scrollbar = ttk.Scrollbar(self.suggestions_frame_inner, orient='vertical', command=self.suggestions_tree.yview, style='Vertical.TScrollbar')
        self.suggestions_tree.configure(yscrollcommand=suggestions_scrollbar.set)
        
        self.suggestions_tree.pack(side='left', fill='both', expand=True)
        suggestions_scrollbar.pack(side='right', fill='y')
        
        self.suggestions_tree.bind('<Double-1>', self.on_suggestion_double_click)
    
    def create_stats_widgets(self, parent):
        """Create statistics widgets"""
        stats_container = ttk.Frame(parent)
        stats_container.pack(fill='x')
        
        self.total_words_var = tk.StringVar(value="0")
        self.misspelled_var = tk.StringVar(value="0")
        self.accuracy_var = tk.StringVar(value="100%")
        
        self.create_stat_card(stats_container, "📊 Total Words", self.total_words_var, 0)
        self.create_stat_card(stats_container, "❌ Wrong Words", self.misspelled_var, 1)
        self.create_stat_card(stats_container, "✅ Accuracy", self.accuracy_var, 2)
    
    def create_stat_card(self, parent, title, textvariable, column):
        """Create individual stat card with a border"""
        card_border = tk.Frame(parent, bg=self.ACCENT_COLOR, bd=0)
        card_border.grid(row=0, column=column, padx=2, pady=2, sticky='ew')
        
        card = ttk.Frame(card_border, style='Card.TFrame')
        card.pack(padx=1, pady=1)

        title_label = ttk.Label(card, text=title, font=self.FONT_BODY, foreground=self.SUBTLE_TEXT_COLOR)
        title_label.pack(pady=(8, 2))
        
        value_label = ttk.Label(card, textvariable=textvariable, font=("Digital-7 Mono", 18, "bold"), foreground=self.TEXT_COLOR)
        value_label.pack(pady=(0, 8))
        
        parent.columnconfigure(column, weight=1)
    
    def setup_text_tags(self):
        """Setup text highlighting tags for the dark theme"""
        self.text_area.tag_configure('misspelled', 
                                    foreground=self.ERROR_COLOR,
                                    underline=True)
    
    def load_model_async(self):
        """Load model in background thread"""
        def load():
            success = self.model.load_model()
            self.root.after(0, lambda: self.on_model_loaded(success))
        
        thread = threading.Thread(target=load, daemon=True)
        thread.start()
    
    def on_model_loaded(self, success):
        """Called when model loading completes"""
        self.progress.stop()
        self.progress.pack_forget()
        
        if success:
            self.status_label.configure(text="✅ System online. Ready for input.", foreground=self.SUCCESS_COLOR)
        else:
            self.status_label.configure(text="❌ Critical Error: Model 'big.txt' not found.", foreground=self.ERROR_COLOR)
            messagebox.showwarning(
                "Model Loading Error",
                "Could not load spell checker model.\n\n"
                "Please download 'big.txt' from:\n"
                "http://norvig.com/big.txt\n\n"
                "And place it in the same directory as this script."
            )
    
    def load_example(self, example):
        """Load example text"""
        self.text_area.delete(1.0, tk.END)
        self.text_area.insert(1.0, example)
        self.check_spelling()
    
    def clear_text(self):
        """Clear all text and highlighting"""
        self.text_area.delete(1.0, tk.END)
        self.clear_results()
    
    def clear_results(self):
        """Clear all results and highlighting"""
        for tag in self.misspelled_tags:
            self.text_area.tag_delete(tag)
        self.misspelled_tags.clear()
        
        for item in self.suggestions_tree.get_children():
            self.suggestions_tree.delete(item)
        
        self.total_words_var.set("0")
        self.misspelled_var.set("0")
        self.accuracy_var.set("100%")
        
        self.misspelled_data.clear()
    
    def on_text_change(self, event=None):
        """Handle text change events"""
        if hasattr(self, '_check_timer'):
            self.root.after_cancel(self._check_timer)
        self._check_timer = self.root.after(750, self.check_spelling)
    
    def on_click(self, event):
        """Handle click on text area"""
        index = self.text_area.index(f"@{event.x},{event.y}")
        tags = self.text_area.tag_names(index)
        for tag in tags:
            if tag.startswith('misspelled_'):
                word = tag.split('_', 1)[1]
                self.show_word_context_menu(event, word, index)
                break
    
    def show_word_context_menu(self, event, word, index):
        """Show context menu for misspelled word"""
        if word not in self.misspelled_data:
            return
        
        context_menu = tk.Menu(self.root, tearoff=0, bg=self.CARD_COLOR, fg=self.TEXT_COLOR,
                               activebackground=self.ACCENT_COLOR, activeforeground=self.BG_COLOR,
                               relief='solid', bd=1, font=self.FONT_BODY)
        suggestions = self.misspelled_data[word][:5]
        
        for suggestion in suggestions:
            context_menu.add_command(label=f"✓ {suggestion}", command=lambda s=suggestion, w=word: self.replace_word(w, s))
        
        if suggestions:
            context_menu.add_separator(background=self.ACCENT_COLOR)
        
        context_menu.add_command(label="╳ Ignore", command=lambda: None)
        
        try:
            context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            context_menu.grab_release()
    
    def check_spelling(self):
        """Check spelling of current text"""
        if not self.model.model_loaded:
            return
        
        text = self.text_area.get(1.0, tk.END).strip()
        if not text:
            self.clear_results()
            return
        
        self.clear_results()
        self.misspelled_data = self.model.check_text(text)
        
        words = re.findall(r'\b\w+\b', text)
        total_words = len(words)
        misspelled_count = len(self.misspelled_data)
        accuracy = round((1 - misspelled_count / max(1, total_words)) * 100, 1) if total_words > 0 else 100
        
        self.total_words_var.set(str(total_words))
        self.misspelled_var.set(str(misspelled_count))
        self.accuracy_var.set(f"{accuracy}%")
        
        self.highlight_misspelled_words(text)
        self.update_suggestions_tree()
        
        if misspelled_count == 0:
            self.status_label.configure(text="✅ Integrity at 100%. No anomalies detected.", foreground=self.SUCCESS_COLOR)
        else:
            self.status_label.configure(text=f"🔍 Found {misspelled_count} anomaly(s). Awaiting correction.", foreground=self.WARNING_COLOR)
    
    def highlight_misspelled_words(self, text):
        """Highlight misspelled words in the text"""
        words = re.finditer(r'\b\w+\b', text)
        
        for match in words:
            word = match.group()
            if word in self.misspelled_data:
                start_idx = f"1.0+{match.start()}c"
                end_idx = f"1.0+{match.end()}c"
                
                tag_name = f'misspelled_{word}'
                self.misspelled_tags.append(tag_name)
                
                self.text_area.tag_add(tag_name, start_idx, end_idx)
                self.text_area.tag_configure(tag_name, foreground=self.ERROR_COLOR, underline=True)
    
    def update_suggestions_tree(self):
        """Update the suggestions tree"""
        for word, suggestions in self.misspelled_data.items():
            suggestions_text = " • ".join(suggestions[:3])
            if len(suggestions) > 3:
                suggestions_text += f" (+{len(suggestions)-3})"
            
            item = self.suggestions_tree.insert('', 'end', text=word, values=(suggestions_text,))
            
            for suggestion in suggestions[:5]:
                self.suggestions_tree.insert(item, 'end', text=f"  ↳ {suggestion}", values=('',))
    
    def on_suggestion_double_click(self, event):
        """Handle double-click on suggestion"""
        item = self.suggestions_tree.selection()[0]
        text = self.suggestions_tree.item(item, 'text')
        
        if text.startswith('  ↳ '):
            suggestion = text[4:]
            parent_item = self.suggestions_tree.parent(item)
            original_word = self.suggestions_tree.item(parent_item, 'text')
            self.replace_word(original_word, suggestion)
        elif not self.suggestions_tree.parent(item):
            if text in self.misspelled_data and self.misspelled_data[text]:
                self.replace_word(text, self.misspelled_data[text][0])
    
    def replace_word(self, original_word, replacement):
        """Replace misspelled word with suggestion"""
        text = self.text_area.get(1.0, tk.END)
        pattern = r'\b' + re.escape(original_word) + r'\b'
        
        # Preserve case: if original was capitalized, capitalize replacement
        if original_word.istitle():
            replacement = replacement.title()
        elif original_word.isupper():
            replacement = replacement.upper()

        new_text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        self.text_area.delete(1.0, tk.END)
        self.text_area.insert(1.0, new_text)
        
        # Re-check spelling automatically after replacement
        self.root.after(100, self.check_spelling)

def main():
    """Main function to run the application"""
    root = tk.Tk()
    root.resizable(True, True)
    root.minsize(900, 650)
    
    root.update_idletasks()
    width = 1100
    height = 750
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    app = ModernSpellChecker(root)
    root.mainloop()

if __name__ == "__main__":
    main()