import string
import re
import numpy as np
from collections import Counter
import streamlit as st
import math

# --- Configuration for Scoring (New) ---
# You can tune these weights
UNIGRAM_WEIGHT = 0.4 # How much the individual word's frequency contributes
BIGRAM_WEIGHT = 0.6  # How much the context (bigrams) contributes
# Note: UNIGRAM_WEIGHT + BIGRAM_WEIGHT doesn't strictly have to be 1,
# but it helps in conceptualizing their relative importance.

# Smoothing constant for bigrams.
# A smaller value (e.g., 1 or a small integer) makes smoothing less aggressive
# compared to len(vocab), allowing more influence from actual bigram counts.
BIGRAM_SMOOTHING_ALPHA = 1 
# --- End Configuration ---

# Load and process corpus
def read_corpus(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        text = file.read().lower()
        words = re.findall(r'\w+', text)
    return words

# Build language model
def build_language_model(corpus):
    # Word frequencies
    word_counts = Counter(corpus)
    total_words = sum(word_counts.values())
    word_probs = {word: count/total_words for word, count in word_counts.items()}
    
    # Bigram frequencies for context
    bigrams = [(corpus[i], corpus[i+1]) for i in range(len(corpus)-1)]
    bigram_counts = Counter(bigrams)
    
    # Pre-calculate counts for denominators in bigram probabilities
    # This helps in efficient calculation of P(word2 | word1)
    first_word_counts = Counter(w1 for w1, w2 in bigrams)
    
    return word_probs, bigram_counts, first_word_counts, set(corpus)

# Edit distance functions (same as before but optimized)
def get_edits(word):
    letters = string.ascii_lowercase
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    
    deletes = [L + R[1:] for L, R in splits if R]
    transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
    replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
    inserts = [L + c + R for L, R in splits for c in letters]
    
    return set(deletes + transposes + replaces + inserts)

def get_edits2(word):
    return set(e2 for e1 in get_edits(word) for e2 in get_edits(e1))

# Get word suggestions
def get_word_suggestions(word, vocab, word_probs, bigram_counts, first_word_counts, max_suggestions=5):
    """Get ranked suggestions for a misspelled word"""
    if word in vocab:
        return []
    
    # Get candidates
    candidates = get_edits(word) & vocab
    if not candidates:
        candidates = get_edits2(word) & vocab
    if not candidates:
        return []
    
    suggestions = []
    vocab_size = len(vocab)
    
    for candidate in candidates:
        # Base word probability (Unigram)
        log_word_prob = math.log(word_probs.get(candidate, 1e-10))
        suggestions.append((candidate, log_word_prob))
    
    # Sort by probability and return top suggestions
    suggestions.sort(key=lambda x: x[1], reverse=True)
    return [word for word, _ in suggestions[:max_suggestions]]

# Check if word is misspelled
def is_misspelled(word, vocab):
    """Check if a word is misspelled (not in vocabulary)"""
    return word.lower() not in vocab and word.isalpha()

# Get all misspelled words with their positions
def get_misspelled_words(text, vocab, word_probs, bigram_counts, first_word_counts):
    """Get all misspelled words with their suggestions"""
    words = re.findall(r'\b\w+\b', text)
    misspelled_data = {}
    
    for word in words:
        word_lower = word.lower()
        if is_misspelled(word_lower, vocab):
            suggestions = get_word_suggestions(word_lower, vocab, word_probs, bigram_counts, first_word_counts)
            if suggestions:
                misspelled_data[word] = suggestions
    
    return misspelled_data

# Initialize the model
@st.cache_data
def load_model():
    try:
        # Try to load a corpus file - you can download 'big.txt' from norvig.com
        corpus = read_corpus('big.txt')
        word_probs, bigram_counts, first_word_counts, vocab = build_language_model(corpus) 
        return word_probs, bigram_counts, first_word_counts, vocab
    except FileNotFoundError:
        st.error("Please download 'big.txt' corpus file from http://norvig.com/big.txt")
        return None, None, None, None

def create_grammarly_style_editor(text, misspelled_data):
    """Create a Grammarly-style editor with inline spell checking"""
    if not text.strip():
        return ""
    
    # Generate unique IDs for each misspelled word instance
    word_id_counter = {}
    
    css_and_js = """
    <style>
    .grammarly-editor {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif;
        font-size: 16px;
        line-height: 1.6;
        padding: 15px;
        border: 2px solid #e1e5e9;
        border-radius: 8px;
        background-color: white;
        min-height: 200px;
        width: 100%;
        outline: none;
        white-space: pre-wrap;
        word-wrap: break-word;
        position: relative;
        overflow-wrap: break-word;
    }
    
    .grammarly-editor:focus {
        border-color: #007bff;
        box-shadow: 0 0 0 3px rgba(0, 123, 255, 0.1);
    }
    
    .misspelled {
        background-image: linear-gradient(45deg, transparent 40%, #dc3545 40%, #dc3545 60%, transparent 60%),
                          linear-gradient(-45deg, transparent 40%, #dc3545 40%, #dc3545 60%, transparent 60%);
        background-size: 4px 4px;
        background-position: 0 100%, 2px 100%;
        background-repeat: repeat-x;
        cursor: pointer;
        position: relative;
        display: inline;
        color: #333;
        border-radius: 2px;
        padding: 1px 0;
    }
    
    .misspelled:hover {
        background-color: rgba(220, 53, 69, 0.1);
    }
    
    .suggestion-popup {
        position: absolute;
        background-color: white;
        color: black;
        padding: 8px 0;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        font-size: 14px;
        white-space: nowrap;
        z-index: 1000;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        opacity: 0;
        visibility: hidden;
        transition: all 0.2s ease-in-out;
        transform: translateY(-5px);
        min-width: 120px;
        max-width: 250px;
        white-space: normal;
    }
    
    .misspelled:hover .suggestion-popup {
        opacity: 1;
        visibility: visible;
        transform: translateY(0);
    }
    
    .suggestion-item {
        background-color: transparent;
        color: #333;
        padding: 8px 16px;
        margin: 0;
        border: none;
        cursor: pointer;
        display: block;
        width: 100%;
        text-align: left;
        font-size: 14px;
        transition: all 0.2s ease;
        font-weight: 500;
        border-radius: 0;
    }
    
    .suggestion-item:hover {
        background-color: #007bff;
        color: white;
    }
    
    .suggestion-item:first-child {
        border-radius: 7px 7px 0 0;
    }
    
    .suggestion-item:last-child {
        border-radius: 0 0 7px 7px;
    }
    
    .suggestion-item:only-child {
        border-radius: 7px;
    }
    
    .popup-header {
        padding: 8px 16px;
        background-color: #f8f9fa;
        border-bottom: 1px solid #dee2e6;
        font-size: 12px;
        color: #6c757d;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .success-message {
        position: fixed;
        top: 20px;
        right: 20px;
        background: #28a745;
        color: white;
        padding: 12px 18px;
        border-radius: 8px;
        font-size: 14px;
        z-index: 10000;
        box-shadow: 0 4px 15px rgba(40, 167, 69, 0.3);
        animation: slideInRight 0.3s ease-out;
        font-weight: 500;
    }
    
    @keyframes slideInRight {
        from { 
            transform: translateX(100%); 
            opacity: 0; 
        }
        to { 
            transform: translateX(0); 
            opacity: 1; 
        }
    }
    
    @keyframes slideOutRight {
        from { 
            transform: translateX(0); 
            opacity: 1; 
        }
        to { 
            transform: translateX(100%); 
            opacity: 0; 
        }
    }
    </style>
    
    <script>
    function replaceWord(element, newWord, originalWord) {
        // Replace the word content
        element.innerHTML = newWord;
        element.classList.remove('misspelled');
        element.style.background = 'none';
        element.style.cursor = 'text';
        
        // Show success feedback
        showReplaceSuccess(originalWord, newWord);
        
        // Update the underlying text area (if we could access it)
        updateStreamlitTextArea(element);
    }
    
    function updateStreamlitTextArea(changedElement) {
        // Get the full text content from the editor
        const editor = document.querySelector('.grammarly-editor');
        const newText = editor.textContent;
        
        // Try to update Streamlit text area (this is a simplified approach)
        // In a real implementation, you'd need to communicate back to Streamlit
        console.log('Updated text:', newText);
    }
    
    function showReplaceSuccess(original, replacement) {
        // Remove any existing success message
        const existing = document.querySelector('.success-message');
        if (existing) {
            existing.remove();
        }
        
        // Create and show a new success message
        const message = document.createElement('div');
        message.className = 'success-message';
        message.textContent = `"${original}" → "${replacement}"`;
        document.body.appendChild(message);
        
        setTimeout(() => {
            message.style.animation = 'slideOutRight 0.3s ease-in';
            setTimeout(() => {
                if (message.parentNode) {
                    message.remove();
                }
            }, 300);
        }, 2500);
    }
    
    function positionPopup(popup, parentElement) {
        const rect = parentElement.getBoundingClientRect();
        const popupRect = popup.getBoundingClientRect();
        const viewportHeight = window.innerHeight;
        const viewportWidth = window.innerWidth;
        
        // Default position below the word
        popup.style.top = '100%';
        popup.style.left = '50%';
        popup.style.transform = 'translateX(-50%)';
        popup.style.marginTop = '5px';
        
        // Check if popup would go off-screen and adjust
        if (rect.bottom + popupRect.height + 10 > viewportHeight) {
            // Position above if no space below
            popup.style.top = 'auto';
            popup.style.bottom = '100%';
            popup.style.marginTop = '0';
            popup.style.marginBottom = '5px';
        }
        
        if (rect.left + popupRect.width / 2 > viewportWidth - 20) {
            // Align to right if would overflow
            popup.style.left = 'auto';
            popup.style.right = '0';
            popup.style.transform = 'none';
        } else if (rect.left - popupRect.width / 2 < 20) {
            // Align to left if would underflow
            popup.style.left = '0';
            popup.style.transform = 'none';
        }
    }
    
    document.addEventListener('DOMContentLoaded', function() {
        const misspelledWords = document.querySelectorAll('.misspelled');
        
        misspelledWords.forEach(function(word) {
            const popup = word.querySelector('.suggestion-popup');
            if (popup) {
                // Position popup on hover
                word.addEventListener('mouseenter', function() {
                    setTimeout(() => positionPopup(popup, word), 10);
                });
                
                // Handle suggestion clicks
                const suggestions = popup.querySelectorAll('.suggestion-item');
                suggestions.forEach(function(suggestion) {
                    suggestion.addEventListener('click', function(e) {
                        e.preventDefault();
                        e.stopPropagation();
                        
                        const newWord = suggestion.textContent.trim();
                        const originalWord = word.childNodes[0].textContent.trim();
                        
                        // Hide popup immediately
                        popup.style.opacity = '0';
                        popup.style.visibility = 'hidden';
                        
                        // Replace the word
                        setTimeout(() => replaceWord(word, newWord, originalWord), 100);
                    });
                });
            }
        });
    });
    </script>
    """
    
    # Process text and highlight misspelled words
    words = re.split(r'(\s+)', text)
    html_parts = []
    
    for part in words:
        if part.strip() and re.match(r'\w+', part):
            word = part.strip()
            if word in misspelled_data:
                if word not in word_id_counter:
                    word_id_counter[word] = 0
                word_id_counter[word] += 1
                unique_id = f"{word}_{word_id_counter[word]}"
                
                suggestions = misspelled_data[word][:4]  # Limit to 4 suggestions for cleaner UI
                suggestions_html = ''.join([f'<div class="suggestion-item">{s}</div>' for s in suggestions])
                
                html_parts.append(
                    f'<span class="misspelled" id="{unique_id}">{part}'
                    f'<div class="suggestion-popup">'
                    f'<div class="popup-header">Suggestions</div>'
                    f'{suggestions_html}'
                    f'</div>'
                    f'</span>'
                )
            else:
                html_parts.append(part)
        else:
            html_parts.append(part)
    
    html_content = ''.join(html_parts)
    
    return f"""
    {css_and_js}
    <div class="grammarly-editor">
        {html_content}
    </div>
    """

# Streamlit UI
st.title("📝 AI Spell Checker with Inline Corrections")
st.write("Type your text below and see misspelled words highlighted with red underlines. Hover over them to see suggestions and click to replace!")

# Load model
word_probs, bigram_counts, first_word_counts, vocab = load_model()

if word_probs is not None:
    # Initialize session state for text
    if 'text_content' not in st.session_state:
        st.session_state.text_content = ""
    
    # Example sentences
    st.subheader("📋 Try these examples:")
    examples = [
        "I havve a gret idee for tomorow",
        "The quik brown fox jumps over the lasy dog",
        "Ths is a vrey importnt mesage",
        "I wnt to the stor yestrday",
        "Plese hlp me wit ths problm",
        "i was wkling on the rood"
    ]
    
    # Create columns for example buttons
    cols = st.columns(2)
    for i, example in enumerate(examples):
        col = cols[i % 2]
        with col:
            if st.button(f"📝 {example[:30]}{'...' if len(example) > 30 else ''}", key=f"example_{i}"):
                st.session_state.text_content = example
                st.rerun()
    
    # Main text input with spell checking overlay
    text_input = st.text_area(
        "Enter your text:",
        value=st.session_state.text_content,
        height=200,
        placeholder="Type your text here and see real-time spell checking...",
        key="main_text_input"
    )
    
    # Update session state
    if text_input != st.session_state.text_content:
        st.session_state.text_content = text_input
    
    # Real-time spell checking with Grammarly-style overlay
    if text_input.strip():
        # Get misspelled words and their suggestions
        misspelled_data = get_misspelled_words(text_input, vocab, word_probs, bigram_counts, first_word_counts)
        
        # Show statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Words checked", len(re.findall(r'\b\w+\b', text_input)))
        with col2:
            st.metric("Misspelled words", len(misspelled_data))
        with col3:
            if misspelled_data:
                accuracy = round((1 - len(misspelled_data) / max(1, len(re.findall(r'\b\w+\b', text_input)))) * 100, 1)
                st.metric("Accuracy", f"{accuracy}%")
            else:
                st.metric("Accuracy", "100%")
        
        if misspelled_data:
            st.subheader("🔍 Interactive Spell Check:")
            st.info("💡 Hover over red underlined words below and click suggestions to correct them instantly!")
            
            # Display the Grammarly-style editor
            grammarly_html = create_grammarly_style_editor(text_input, misspelled_data)
            st.components.v1.html(grammarly_html, height=300)
            
            # Show detailed suggestions in an expander
            with st.expander("📋 All Suggestions", expanded=False):
                for word, suggestions in misspelled_data.items():
                    st.write(f"**'{word}'** → {', '.join(suggestions[:5])}")
        else:
            st.success("✅ Perfect! No spelling errors found!")
            
            # Still show the text in a clean format
            clean_html = f"""
            <style>
            .clean-text {{
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif;
                font-size: 16px;
                line-height: 1.6;
                padding: 20px;
                border: 2px solid #28a745;
                border-radius: 8px;
                background-color: #f8fff9;
                color: #155724;
                white-space: pre-wrap;
                word-wrap: break-word;
            }}
            </style>
            <div class="clean-text">{text_input}</div>
            """
            st.components.v1.html(clean_html, height=200)
    else:
        st.info("👆 Enter some text above to start spell checking!")

else:
    st.info("""
    To use this spell checker, please:
    1. Download the corpus file from: http://norvig.com/big.txt
    2. Save it as 'big.txt' in the same directory as this script
    3. Refresh the page
    """)

# Add footer with tips
st.markdown("---")
st.markdown("""
**💡 Tips for best results:**
- The spell checker works best with common English words
- Proper nouns might be flagged as misspelled
- The AI learns from a large corpus of text to suggest the most likely corrections
- Hover and click functionality works in the interactive preview area
""")