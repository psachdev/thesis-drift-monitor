"""Module 3 -- retrieval.

Module 1 goes from a document to claims. Module 3 goes the other way: start
from a claim you already have, and find the one paragraph in a long document
that settles it.

The pieces, in the order the data flows:

    documents.py   turn a filing (HTML or text) into blocks: headings,
                   paragraphs, tables
    chunking.py    cut those blocks into chunks, four different ways
    search.py      find chunks: exact words, meaning, or both, with an
                   optional filter on where the chunk sits
    answer_key.py  the questions with the right paragraph marked by hand,
                   and the scoring
    reader.py      the model reads ONE chunk and must quote its sentence;
                   Python checks the quote is really there

Nothing here needs a database. A few hundred chunks fit in a list.
"""
