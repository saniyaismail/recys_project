from flask import Flask, request, jsonify, send_file, send_from_directory
import pandas as pd
import numpy as np
import os
import sys

app = Flask(__name__, static_folder='static')

# ── CONFIG: adjust these paths to match your machine ──────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_DIR = os.path.expanduser(
    '~/Downloads/Personalized-Visual-Art-Recommendation-master_1/Personalized-Visual-Art-Recommendation-master'
)

# your images are in the same main folder as app.py
WIKI_ART_ROOT = os.path.expanduser(
    '~/Downloads/Personalized-Visual-Art-Recommendation-master_1'
)

# manifest is inside subset_images
MANIFEST_PATH = os.path.join(PROJECT_DIR, 'manifest.csv')
COS_MAT_PATH    = os.path.join(PROJECT_DIR, 'resources', 'matrices', 'lda', 'cosine-mat.npy')
# ──────────────────────────────────────────────────────────────────────────────

# Load manifest once at startup
painting_df = pd.read_csv(MANIFEST_PATH)

def get_id_column(df):
    for col in ['painting_id', 'filename', 'filepath']:
        if col in df.columns:
            return col
    raise ValueError("No supported id column found in manifest.")

ID_COL = get_id_column(painting_df)

def pid2index(painting_id):
    try:
        return painting_df.loc[painting_df[ID_COL] == painting_id].index[0]
    except IndexError:
        return None

def index2row(index):
    return painting_df.iloc[index]

def recommend(liked_ids, top_n=10):
    cos_mat = np.load(COS_MAT_PATH)
    index_list = [pid2index(pid) for pid in liked_ids]
    invalid = [liked_ids[i] for i, idx in enumerate(index_list) if idx is None]
    if invalid:
        raise ValueError(f"Painting(s) not found in manifest: {invalid}")

    score_list = []
    for idx in index_list:
        score = cos_mat[idx].copy()
        score[idx] = 0
        score_list.append(score)

    avg_score = np.sum(score_list, axis=0) / len(index_list)
    top_indices = sorted(range(len(avg_score)), key=lambda i: avg_score[i], reverse=True)[:top_n]
    return [index2row(i) for i in top_indices]


@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/api/paintings', methods=['GET'])
def list_paintings():
    """Return all painting filenames so the frontend can validate uploads."""
    filenames = painting_df['filename'].dropna().tolist() if 'filename' in painting_df.columns else []
    return jsonify({'filenames': filenames})


@app.route('/api/recommend', methods=['POST'])
def api_recommend():
    data = request.get_json()
    liked = data.get('liked', [])
    top_n = int(data.get('top_n', 10))

    if not liked:
        return jsonify({'error': 'No painting ids provided.'}), 400

    try:
        rows = recommend(liked, top_n)
    except ValueError as e:
        return jsonify({'error': str(e)}), 404

    results = []
    for row in rows:
        filepath = row.get('filepath', '')
        results.append({
            'filename': row.get('filename', ''),
            'filepath': filepath,
            'genre':    row.get('genre', ''),
            'artist':   row.get('artist', ''),
            'caption':  row.get('caption', ''),
        })

    return jsonify({'recommendations': results})


@app.route('/api/image')
def serve_image():
    """Serve an image by its relative filepath (e.g. wikiart_5k/Expressionism/foo.jpg)."""
    rel = request.args.get('path', '')
    if not rel:
        return 'No path provided', 400
    full = os.path.join(WIKI_ART_ROOT, rel)
    if not os.path.isfile(full):
        return f'Image not found: {full}', 404
    return send_file(full)


if __name__ == '__main__':
    print(f"PROJECT_DIR  : {PROJECT_DIR}")
    print(f"WIKI_ART_ROOT: {WIKI_ART_ROOT}")
    print(f"Manifest rows: {len(painting_df)}")
    app.run(debug=True, port=5000)
