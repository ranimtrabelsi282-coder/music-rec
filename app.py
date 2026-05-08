import streamlit as st
import pandas as pd
import requests
from sqlalchemy import create_engine
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime
import plotly.express as px

st.set_page_config(
    page_title="Music Recommender",
    page_icon="🎵",
    layout="wide"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    
    * { font-family: 'Poppins', sans-serif; }
    .stApp { background-color: #ffffff; }
    
    section[data-testid="stSidebar"] {
        background-color: #fff8f8;
        border-right: 1px solid #f0e0e0;
    }
    
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #e60023;
        text-align: center;
        padding-top: 20px;
        letter-spacing: -1px;
    }
    
    .subtitle {
        text-align: center;
        color: #767676;
        font-size: 0.9rem;
        font-weight: 400;
        margin-bottom: 30px;
    }
    
    .divider {
        border: none;
        height: 1px;
        background-color: #efefef;
        margin: 20px 0;
    }
    
    .stat-card {
        background: white;
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border: 1px solid #f0f0f0;
    }
    
    .stat-number { color: #e60023; font-size: 2rem; font-weight: 700; }
    .stat-label { color: #767676; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; }
    
    .profile-card {
        background: white;
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border: 1px solid #f0f0f0;
    }
    
    .profile-label { color: #767676; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 5px; }
    .profile-value { color: #111111; font-size: 1.3rem; font-weight: 700; margin: 0; }
    
    .section-title {
        color: #111111;
        font-size: 1.2rem;
        font-weight: 700;
        margin: 20px 0 15px 0;
        padding-bottom: 8px;
        border-bottom: 2px solid #e60023;
        display: inline-block;
    }
    
    .pin-card {
        background: white;
        border-radius: 16px;
        padding: 18px;
        margin: 10px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border: 1px solid #f0f0f0;
        overflow: hidden;
    }
    
    .pin-title { color: #111111; font-weight: 600; font-size: 0.95rem; margin-bottom: 4px; }
    .pin-artist { color: #767676; font-size: 0.82rem; margin: 2px 0; }
    .pin-genre { color: #e60023; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; margin: 2px 0; }
    .pin-explanation { color: #767676; font-size: 0.75rem; font-style: italic; margin-top: 8px; padding-top: 8px; border-top: 1px solid #f0f0f0; }
    .pin-rating { color: #111111; font-size: 0.8rem; font-weight: 500; margin: 4px 0; }
    
    .badge { display: inline-block; border-radius: 20px; padding: 2px 10px; font-size: 0.65rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; margin-left: 6px; }
    .badge-trending { background-color: #ffe0e0; color: #e60023; }
    .badge-top { background-color: #e8f5e9; color: #2e7d32; }
    .badge-similar { background-color: #e3f2fd; color: #1565c0; }
    
    .col-header {
        background-color: #e60023;
        color: white;
        border-radius: 12px;
        padding: 10px 18px;
        text-align: center;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 12px;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    .progress-bar-container { background: #f0f0f0; border-radius: 10px; height: 5px; margin: 6px 0; }
    .progress-bar { background: linear-gradient(90deg, #e60023, #ff5f73); border-radius: 10px; height: 5px; }
    
    .eval-card {
        background: white;
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-top: 3px solid #e60023;
    }
    
    .eval-number { color: #e60023; font-size: 2rem; font-weight: 700; }
    .eval-label { color: #767676; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; }
    
    .youtube-btn {
        background-color: #e60023;
        color: white;
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 0.7rem;
        font-weight: 600;
        text-decoration: none;
        display: inline-block;
        margin-top: 8px;
        letter-spacing: 1px;
        text-transform: uppercase;
    }
    
    .footer {
        text-align: center;
        color: #767676;
        font-size: 0.8rem;
        padding: 20px;
        border-top: 1px solid #efefef;
        margin-top: 30px;
    }
</style>
""", unsafe_allow_html=True)

def get_pochette(titre, artiste):
    try:
        query = f"{titre} {artiste}".replace(' ', '+')
        url = f"https://itunes.apple.com/search?term={query}&media=music&limit=1"
        response = requests.get(url, timeout=3)
        data = response.json()
        if data['resultCount'] > 0:
            return data['results'][0]['artworkUrl100'].replace('100x100', '300x300')
    except:
        pass
    return 'https://via.placeholder.com/300x300/e60023/ffffff?text=Music'

@st.cache_resource
def load_data():
    engine = create_engine('postgresql://postgres:0000@localhost/MusiqueDB')
    df_chansons = pd.read_sql("SELECT * FROM Chansons", engine)
    df_utilisateurs = pd.read_sql("SELECT * FROM Utilisateurs", engine)
    df_ecoutes = pd.read_sql("SELECT * FROM Ecoutes", engine)
    return df_chansons, df_utilisateurs, df_ecoutes

df_chansons, df_utilisateurs, df_ecoutes = load_data()

df_chansons['profil'] = df_chansons['genre'] + ' ' + df_chansons['description']
tfidf = TfidfVectorizer()
matrice_tfidf = tfidf.fit_transform(df_chansons['profil'])
similarite = cosine_similarity(matrice_tfidf, matrice_tfidf)

df_ecoutes['date_ecoute'] = pd.to_datetime(df_ecoutes['date_ecoute'])
aujourd_hui = datetime.now()
df_ecoutes['jours_passes'] = (aujourd_hui - df_ecoutes['date_ecoute']).dt.days
df_ecoutes['poids_temps'] = 1 / (df_ecoutes['jours_passes'] + 1)

matrice_notes = df_ecoutes.pivot_table(
    index='id_utilisateur', columns='id_chanson', values='note', fill_value=0)
similarite_utilisateurs = pd.DataFrame(
    cosine_similarity(matrice_notes),
    index=matrice_notes.index, columns=matrice_notes.index)

# Header
st.markdown('<h1 class="main-title">Music Recommender</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Decouvrez de la musique adaptee a vos gouts</p>', unsafe_allow_html=True)
st.markdown('<hr class="divider">', unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("### Parametres")
st.sidebar.markdown("---")
utilisateur_choisi = st.sidebar.selectbox("Utilisateur", df_utilisateurs['nom'].tolist())
chanson_choisie = st.sidebar.selectbox("Chanson de reference", df_chansons['titre'].tolist())
st.sidebar.markdown("---")
nb_recommandations = st.sidebar.slider("Nombre de recommandations", min_value=3, max_value=10, value=5)
st.sidebar.markdown("---")
st.sidebar.markdown("<p style='color:#767676; font-size:0.75rem; text-align:center;'>.</p>", unsafe_allow_html=True)

id_utilisateur = df_utilisateurs[df_utilisateurs['nom'] == utilisateur_choisi]['id_utilisateur'].values[0]
genre_prefere = df_utilisateurs[df_utilisateurs['nom'] == utilisateur_choisi]['genre_prefere'].values[0]
chansons_ecoutees = df_ecoutes[df_ecoutes['id_utilisateur'] == id_utilisateur]['id_chanson'].tolist()

# Statistiques
st.markdown('<p class="section-title">Statistiques Globales</p>', unsafe_allow_html=True)
note_moyenne = df_ecoutes['note'].mean()
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""<div class='stat-card'>
        <p class='stat-number'>{len(df_utilisateurs)}</p>
        <p class='stat-label'>Utilisateurs</p>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class='stat-card'>
        <p class='stat-number'>{len(df_chansons)}</p>
        <p class='stat-label'>Chansons</p>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class='stat-card'>
        <p class='stat-number'>{len(df_ecoutes)}</p>
        <p class='stat-label'>Ecoutes</p>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class='stat-card'>
        <p class='stat-number'>{note_moyenne:.1f}</p>
        <p class='stat-label'>Note Moyenne</p>
    </div>""", unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# Profil
st.markdown(f'<p class="section-title">Profil — {utilisateur_choisi}</p>', unsafe_allow_html=True)
p1, p2, p3 = st.columns(3)
with p1:
    st.markdown(f"""<div class='profile-card'>
        <p class='profile-label'>Utilisateur</p>
        <p class='profile-value'>{utilisateur_choisi}</p>
    </div>""", unsafe_allow_html=True)
with p2:
    st.markdown(f"""<div class='profile-card'>
        <p class='profile-label'>Genre Prefere</p>
        <p class='profile-value'>{genre_prefere}</p>
    </div>""", unsafe_allow_html=True)
with p3:
    st.markdown(f"""<div class='profile-card'>
        <p class='profile-label'>Chansons Ecoutees</p>
        <p class='profile-value'>{len(chansons_ecoutees)}</p>
    </div>""", unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# Graphiques
st.markdown('<p class="section-title">Analyses Musicales</p>', unsafe_allow_html=True)
g1, g2 = st.columns(2)

with g1:
    genre_counts = df_chansons['genre'].value_counts().reset_index()
    genre_counts.columns = ['Genre', 'Nombre']
    fig1 = px.pie(genre_counts, values='Nombre', names='Genre',
                  title="Repartition des Genres",
                  color_discrete_sequence=['#e60023', '#ff5f73', '#ff8c94', '#ffb3ba', '#ffd6d6', '#ffe8e8', '#fff0f0'])
    fig1.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                       font_color='#111111', font_family='Poppins', title_font_color='#111111', title_font_size=14)
    st.plotly_chart(fig1, use_container_width=True)

with g2:
    top_chansons = df_ecoutes.groupby('id_chanson')['note'].mean().reset_index()
    top_chansons = top_chansons.merge(df_chansons[['id_chanson', 'titre']], on='id_chanson')
    top_chansons = top_chansons.sort_values('note', ascending=False).head(5)
    fig2 = px.bar(top_chansons, x='titre', y='note', title="Top 5 Chansons les Mieux Notees",
                  color='note', color_continuous_scale=['#ffb3ba', '#ff5f73', '#e60023'])
    fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                       font_color='#111111', font_family='Poppins', title_font_color='#111111', title_font_size=14,
                       xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor='#f0f0f0'))
    st.plotly_chart(fig2, use_container_width=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# Recommandations
st.markdown(f'<p class="section-title">Recommandations pour {utilisateur_choisi}</p>', unsafe_allow_html=True)
col_a, col_b, col_c = st.columns(3)

with col_a:
    st.markdown('<div class="col-header">Contenu Similaire</div>', unsafe_allow_html=True)
    idx = df_chansons[df_chansons['titre'] == chanson_choisie].index[0]
    scores = sorted(list(enumerate(similarite[idx])), key=lambda x: x[1], reverse=True)
    count = 0
    for i, score in scores[1:]:
        chanson = df_chansons.iloc[i]
        if chanson['id_chanson'] not in chansons_ecoutees:
            progress = int(score * 100)
            pochette = get_pochette(chanson['titre'], chanson['artiste'])
            badge = ""
            if score > 0.3:
                badge = "<span class='badge badge-top'>Top</span>"
            elif score > 0.15:
                badge = "<span class='badge badge-similar'>Similaire</span>"
            youtube_link = f"https://www.youtube.com/results?search_query={chanson['titre'].replace(' ', '+')}+{chanson['artiste'].replace(' ', '+')}"
            st.markdown(f"""<div class='pin-card'>
                <img src='{pochette}' style='width:65px; height:65px; border-radius:10px; object-fit:cover; float:left; margin-right:12px; margin-bottom:5px;'>
                <p class='pin-title'>{chanson['titre']}{badge}</p>
                <p class='pin-artist'>{chanson['artiste']}</p>
                <p class='pin-genre'>{chanson['genre']}</p>
                <div style='clear:both;'></div>
                <div class='progress-bar-container'><div class='progress-bar' style='width:{progress}%'></div></div>
                <p class='pin-explanation'>Recommande car vous avez aime des elements similaires a "{chanson_choisie}"</p>
                <a href='{youtube_link}' target='_blank' class='youtube-btn'>Ecouter</a>
            </div>""", unsafe_allow_html=True)
            count += 1
            if count == nb_recommandations:
                break

with col_b:
    st.markdown('<div class="col-header">Utilisateurs Similaires</div>', unsafe_allow_html=True)
    utilisateurs_similaires = similarite_utilisateurs[id_utilisateur].sort_values(ascending=False)
    utilisateurs_similaires = utilisateurs_similaires.drop(id_utilisateur).head(3).index.tolist()
    chansons_collab = []
    for u in utilisateurs_similaires:
        ecoutes = df_ecoutes[(df_ecoutes['id_utilisateur'] == u) & (df_ecoutes['note'] >= 4)]
        for _, row in ecoutes.iterrows():
            if row['id_chanson'] not in chansons_ecoutees:
                chansons_collab.append(row['id_chanson'])
    chansons_collab = list(set(chansons_collab))[:nb_recommandations]
    for id_chanson in chansons_collab:
        chanson = df_chansons[df_chansons['id_chanson'] == id_chanson].iloc[0]
        note_moy = df_ecoutes[df_ecoutes['id_chanson'] == id_chanson]['note'].mean()
        pochette = get_pochette(chanson['titre'], chanson['artiste'])
        badge = "<span class='badge badge-top'>Top</span>" if note_moy >= 4.5 else "<span class='badge badge-similar'>Populaire</span>"
        youtube_link = f"https://www.youtube.com/results?search_query={chanson['titre'].replace(' ', '+')}+{chanson['artiste'].replace(' ', '+')}"
        st.markdown(f"""<div class='pin-card'>
            <img src='{pochette}' style='width:65px; height:65px; border-radius:10px; object-fit:cover; float:left; margin-right:12px; margin-bottom:5px;'>
            <p class='pin-title'>{chanson['titre']}{badge}</p>
            <p class='pin-artist'>{chanson['artiste']}</p>
            <p class='pin-genre'>{chanson['genre']}</p>
            <div style='clear:both;'></div>
            <p class='pin-rating'>Note moyenne : {note_moy:.1f} / 5</p>
            <p class='pin-explanation'>Recommande car des utilisateurs similaires ont aime cette chanson</p>
            <a href='{youtube_link}' target='_blank' class='youtube-btn'>Ecouter</a>
        </div>""", unsafe_allow_html=True)

with col_c:
    st.markdown('<div class="col-header">Tendances</div>', unsafe_allow_html=True)
    tendances = df_ecoutes.groupby('id_chanson').apply(
        lambda x: (x['note'] * x['poids_temps']).sum()
    ).reset_index()
    tendances.columns = ['id_chanson', 'score']
    tendances = tendances.sort_values('score', ascending=False)
    tendances = tendances[~tendances['id_chanson'].isin(chansons_ecoutees)]
    count = 0
    for _, row in tendances.iterrows():
        chanson = df_chansons[df_chansons['id_chanson'] == row['id_chanson']].iloc[0]
        note_moy = df_ecoutes[df_ecoutes['id_chanson'] == row['id_chanson']]['note'].mean()
        pochette = get_pochette(chanson['titre'], chanson['artiste'])
        youtube_link = f"https://www.youtube.com/results?search_query={chanson['titre'].replace(' ', '+')}+{chanson['artiste'].replace(' ', '+')}"
        st.markdown(f"""<div class='pin-card'>
            <img src='{pochette}' style='width:65px; height:65px; border-radius:10px; object-fit:cover; float:left; margin-right:12px; margin-bottom:5px;'>
            <p class='pin-title'>{chanson['titre']}<span class='badge badge-trending'>Tendance</span></p>
            <p class='pin-artist'>{chanson['artiste']}</p>
            <p class='pin-genre'>{chanson['genre']}</p>
            <div style='clear:both;'></div>
            <p class='pin-rating'>Note moyenne : {note_moy:.1f} / 5</p>
            <p class='pin-explanation'>Recommande car il est recent ou tendance en ce moment</p>
            <a href='{youtube_link}' target='_blank' class='youtube-btn'>Ecouter</a>
        </div>""", unsafe_allow_html=True)
        count += 1
        if count == nb_recommandations:
            break

# Evaluation
st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown('<p class="section-title">Evaluation du Systeme</p>', unsafe_allow_html=True)
e1, e2, e3 = st.columns(3)
with e1:
    st.markdown("""<div class='eval-card'>
        <p class='eval-number'>0.09</p>
        <p class='eval-label'>Precision @ 5</p>
    </div>""", unsafe_allow_html=True)
with e2:
    st.markdown("""<div class='eval-card'>
        <p class='eval-number'>0.21</p>
        <p class='eval-label'>Rappel @ 5</p>
    </div>""", unsafe_allow_html=True)
with e3:
    st.markdown("""<div class='eval-card'>
        <p class='eval-number'>0.11</p>
        <p class='eval-label'>NDCG @ 5</p>
    </div>""", unsafe_allow_html=True)