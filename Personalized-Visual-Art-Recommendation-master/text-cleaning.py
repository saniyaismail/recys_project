import spacy
import pandas as pd
import numpy as np
import re
import gensim
from gensim.corpora import Dictionary
from gensim import corpora
import pickle
import os
import argparse


"""This class is used to perform text cleaning on a painting description dataset. 
    Multiple Natural Language Processing (NLP) technqiues are used in order remove 
    meaningless information from the dataset."""

class PreprocessingText:
    
    
        path_to_dataset = 'manifest.csv'
        path_to_preprocessed = 'resources/datasets/preprocessed/'

        def __init__(self, path_to_dataset=None, path_to_preprocessed=None):
            if path_to_dataset is not None:
                self.path_to_dataset = path_to_dataset
            if path_to_preprocessed is not None:
                self.path_to_preprocessed = path_to_preprocessed

        def get_text_column(self, df):
            """Pick the first supported text column from the dataset."""
            for column in ['merged_description', 'caption', 'description', 'text']:
                if column in df.columns:
                    return column
            raise ValueError(
                "Could not find a supported text column. Expected one of "
                "['merged_description', 'caption', 'description', 'text']."
            )


        def clean_dataframe(self, df):
            """We apply a transformation to each row of the dataframe using the function replace_break_balise
            Input: 
                    df: dataframe of paintings
            Output:
                    df: dataframe were break lines are removed
            """
            pd.set_option("display.max_colwidth", 1000)
            text_column = self.get_text_column(df)
            df[text_column] = (
                df[text_column]
                .fillna('')
                .astype(str)
                .apply(self.replace_break_balise)
            )
            return df
        
        
        def replace_break_balise(self, text):
            """From the index, returns the painting ID from the paintings dataframe
            Input: 
                    text
            Output:
                    text: breaklines + <p> </p> balises removed
            """
            text = text.replace('\n', '')
            text = text.replace('<p>', '')
            text = text.replace('</p>', '')
            return text


        def dataframe2text(self, df):
            """We transform the dataframe into a raw text format 
            Input: 
                    df: dataframe of paintings
            Output:
                    text
            """
            text_column = self.get_text_column(df)
            text = df[text_column].to_string(index=False)
            text = re.sub(' +', ' ', text).replace('<br>', '')
            text = text.replace('\n ', ' \n')
            return text


        def add_stopwords(self, text, nlp):
            """Add additional stopwords"""
            # Removing additional stopwords related to our context
            my_stop_words = ["'s", 'be', 'work', 'painting', 'early', 'small', 'know', 'appear', 'depict', 'tell', 'type', 'apparently', 'paint', 'show', 'probably', 'picture', 'left', 'right', 'date', 'suggest', 'hold', 'de', 'see', 'represent', 'paint']
            for stopword in my_stop_words:
                nlp.vocab[stopword].is_stop = True
            doc = nlp(text)
            return doc, nlp

        def clean_text(self, doc, nlp):
            """Remove stopwords, punctuation and numbers from the text"""
            # we add some words to the stop word list
            texts, article, skl_texts = [], [], []
            for w in doc:
                # if it's not a stop word or punctuation mark, add it to our article!
                if w.text != '\n' and not w.is_stop and not nlp.vocab[w.lemma_].is_stop and not w.is_punct and not w.like_num:
                    # we add the lematized version of the word
                    article.append(w.lemma_)
                # if it's a new line, it means we're onto our next document
                if w.text == '\n':
                    skl_texts.append(' '.join(article))
                    texts.append(article)
                    article = []
            # Capture the final document even when the source text does not end with a newline.
            if article:
                skl_texts.append(' '.join(article))
                texts.append(article)
            for li in texts:
                if ' ' in li:
                    li.remove(' ')
            return [tokens for tokens in texts if tokens]


        # We wrap all the preprocessing in one function for future reusability
        def preprocess(self, text):
            nlp = spacy.load('en_core_web_sm')
            nlp.max_length = 10000000
            doc, nlp = self.add_stopwords(text, nlp)
            texts = self.clean_text(doc, nlp)
            bigram = gensim.models.Phrases(texts)
            list_words = [bigram[line] for line in texts]
            dictionary = Dictionary(texts)
            # Keep filtering gentle for smaller custom datasets.
            no_below = max(1, min(10, len(texts) // 100))
            dictionary.filter_extremes(no_below=no_below, no_above=0.8)
            if len(dictionary) == 0:
                dictionary = Dictionary(list_words)
            corpus = [dictionary.doc2bow(word) for word in list_words]
            return list_words, dictionary, corpus
        
        def save_listwords(self, list_words, path_to_preprocessed):
            with open(path_to_preprocessed+'list_words.txt', "wb") as fp:   #Pickling
                pickle.dump(list_words, fp)
                
                
        def save_dictionary(self, dictionary, path_to_preprocessed):
            dictionary.save(path_to_preprocessed+'dict')
            
        
        def save_corpus(self, corpus, path_to_preprocessed):
            corpora.MmCorpus.serialize(path_to_preprocessed+'corpus', corpus)


        def main(self):
            os.makedirs(self.path_to_preprocessed, exist_ok=True)
            df = pd.read_csv(self.path_to_dataset)
            cleaned_df = self.clean_dataframe(df)
            text = self.dataframe2text(cleaned_df)
            list_words, dictionary, corpus = self.preprocess(text)
            self.save_listwords(list_words, self.path_to_preprocessed)
            self.save_dictionary(dictionary, self.path_to_preprocessed)
            self.save_corpus(corpus, self.path_to_preprocessed)
            return list_words, dictionary, corpus
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Clean a painting-description dataset for LDA training.')
    parser.add_argument(
        '--dataset',
        default='manifest.csv',
        help='Path to the CSV dataset containing painting descriptions.',
    )
    parser.add_argument(
        '--output-dir',
        default='resources/datasets/preprocessed/',
        help='Directory where the cleaned corpus, dictionary and word list will be saved.',
    )
    args = parser.parse_args()

    p = PreprocessingText(path_to_dataset=args.dataset, path_to_preprocessed=args.output_dir)
    texts, dictionary, corpus = p.main()
    
