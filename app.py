# ========== IMPORT LIBRARIES ==========
import numpy as np, pandas as pd, shap, streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# ========== INPUT COLUMNS AND DIABETES NOTES (used by the chatbot) ==========
COLS = ["Age", "Glucose", "BMI", "BloodPressure", "DiabetesPedigreeFunction"]
NAMES = ["Age", "Glucose", "BMI", "Diastolic BP", "Family history score"]
# Starter notes. Replace with text from WHO / ICMR documents and cite them.
NOTES = [
 "Blood glucose: high blood sugar is the main sign of diabetes. A doctor confirms it with tests such as fasting glucose or HbA1c.",
 "BMI is weight divided by height squared. Excess body weight raises the risk of type 2 diabetes.",
 "Exercise: at least 150 minutes of moderate physical activity a week helps lower the risk of type 2 diabetes.",
 "Diet and food: eat more vegetables, whole grains and pulses, and cut down on sugary drinks and refined food.",
 "Family history: having a parent, brother or sister with diabetes raises your risk.",
 "Symptoms of diabetes include thirst, frequent urination, tiredness, blurred vision and weight loss.",
 "Blood pressure: high blood pressure often occurs with diabetes and adds to heart and kidney risk.",
]

# ========== TRAIN 4 ML MODELS AND PICK THE BEST ONE ==========
@st.cache_resource
def train():
    df = pd.read_csv("diabetes.csv")
    X, y = df[COLS].astype(float), df["Outcome"]
    for c in ["Glucose", "BMI", "BloodPressure"]:
        X[c] = X[c].replace(0, np.nan)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    models = {
        "Logistic Regression": LogisticRegression(),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05),
    }
    pipes, rows = {}, []
    for name, m in models.items():
        p = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
        cv = cross_val_score(p, Xtr, ytr, cv=5, scoring="roc_auc").mean()
        p.fit(Xtr, ytr)
        rows.append([name, cv, roc_auc_score(yte, p.predict_proba(Xte)[:, 1]),
                     recall_score(yte, p.predict(Xte))])
        pipes[name] = p
    table = pd.DataFrame(rows, columns=["Model", "CV ROC-AUC", "Test ROC-AUC", "Test recall"])
    best = table.loc[table["CV ROC-AUC"].idxmax(), "Model"]
    return pipes[best], best, table, Xtr.sample(50, random_state=1)

# ========== BACKUP ANSWER FROM SAVED NOTES (if the AI fails) ==========
def answer(q):
    v = TfidfVectorizer(stop_words="english")
    m = v.fit_transform(NOTES + [q])
    s = cosine_similarity(m[-1], m[:-1])[0]
    return NOTES[s.argmax()] if s.max() > 0 else "I don't have that in my notes. Please ask a doctor."

# ========== PAGE TITLE AND MODEL LOADING ==========
st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺")
st.title("🩺 Diabetes Risk Predictor")
st.caption("A student project. This is an estimate, not a diagnosis.")
model, best, table, background = train()

# ========== SIDEBAR SLIDERS FOR PATIENT DETAILS ==========
st.sidebar.header("Patient details")
st.sidebar.caption("Move the sliders to see how the estimate changes.")
vals = [st.sidebar.slider("Age", 21, 80, 35),
        st.sidebar.slider("Glucose, 2-hour test (mg/dL)", 50, 200, 110),
        st.sidebar.slider("BMI", 15.0, 60.0, 27.0),
        st.sidebar.slider("Diastolic BP (mm Hg)", 40, 120, 72),
        st.sidebar.slider("Family history score", 0.05, 2.5, 0.4)]
# ========== PREDICT THE RISK ==========
x = pd.DataFrame([vals], columns=COLS)
risk = model.predict_proba(x)[0, 1]
st.metric("Estimated risk", f"{risk:.0%}")

# ========== SHAP CHART: EXPLAINS THE ESTIMATE ==========
st.subheader("What moved this estimate")
ex = shap.Explainer(lambda a: model.predict_proba(pd.DataFrame(a, columns=COLS))[:, 1],
                    background.fillna(background.median()), feature_names=NAMES)
sv = ex(x)
effects = sv.values[0]
fig, ax = plt.subplots(figsize=(6, 3))
ax.barh(NAMES, effects, color=["firebrick" if e > 0 else "seagreen" for e in effects])
ax.set_xlabel("Effect on risk (red raises, green lowers)")
st.pyplot(fig)

# ========== DOWNLOADABLE REPORT ==========
report = "Diabetes risk report (estimate, not a diagnosis)\n\n"
report += "".join(f"{n}: {v} (effect {e:+.2f})\n" for n, v, e in zip(NAMES, vals, effects))
report += f"\nEstimated risk: {risk:.0%}\nModel: {best}\n"
st.download_button("Download report", report, "report.txt")

# ========== SCROLLING HEALTHY FOOD CARDS ==========
st.subheader("Healthy food guide")
PEXELS = "https://images.pexels.com/photos/{0}/pexels-photo-{0}.jpeg?auto=compress&cs=tinysrgb&w=200"
FOODS = [(39309054, "Apple", "Choose whole fruit instead of fruit juice."),
         (7330428, "Broccoli", "Fill half your plate with vegetables."),
         (9030135, "Carrot", "A crunchy vegetable for snacks and salads."),
         (4399936, "Banana", "Fruit has natural sugar, so watch the portion."),
         (5785658, "Avocado", "Has healthy fats. Eat in small portions."),
         (842545, "Balanced meal", "Half vegetables, a quarter protein, a quarter whole grains.")]
cards = "".join(
    f'<div class="card"><img src="{PEXELS.format(i)}" alt="{name}">'
    f'<div><b>{name}</b><br>{tip}</div></div>' for i, name, tip in FOODS)
st.html(f"""<style>
.win {{height:380px; overflow:hidden; perspective:900px}}
.roll {{animation:roll 30s linear infinite}}
.win:hover .roll {{animation-play-state:paused}}
@keyframes roll {{from {{transform:translateY(-50%)}} to {{transform:translateY(0)}}}}
.card {{display:flex; align-items:center; gap:18px; margin:0 12px; padding:14px 14px; margin-bottom:14px;
  border-radius:16px; background:#E6F4F1; color:#12302C; transform:rotateY(-6deg);
  box-shadow:8px 8px 16px rgba(0,0,0,.18)}}
.card img {{width:90px; height:90px; object-fit:cover; border-radius:14px}}
@media (prefers-reduced-motion:reduce) {{.roll {{animation:none}} .win {{overflow:auto}}}}
</style><div class="win"><div class="roll">{cards}{cards}</div></div>""")
st.caption("General guidance, not a personal diet plan. Photos from Pexels.")

# ========== FALLING FOOD PHOTOS IN THE BACKGROUND ==========
drops = "".join(
    f'<img class="food" src="{PEXELS.format(f[0])}" alt="" '
    f'style="left:{n * 16 + 3}%; animation-delay:-{n * 7 % 16}s;">'
    for n, f in enumerate(FOODS))
st.markdown("""<style>
.food {position:fixed; top:-100px; width:80px; height:80px; object-fit:cover;
       border-radius:50%; opacity:0.2; pointer-events:none; z-index:1;
       animation:fall 16s linear infinite;}
@keyframes fall {to {transform:translateY(115vh) rotate(360deg);}}
@media (prefers-reduced-motion: reduce) {.food {display:none;}}
</style>""" + drops, unsafe_allow_html=True)

# ========== CHAT MEMORY AND HUMOUR SLIDER ==========
if "chat" not in st.session_state:
    st.session_state.chat = []
    st.session_state.chat_open = False

# Sidebar widgets must stay outside the fragment
humour = st.sidebar.slider("Chatbot humour", 0, 10, 3)

# ========== DESIGN OF THE CHAT BUTTON AND CHAT PANEL (CSS) ==========
st.html("""<style>
/* Animated icon */
.st-key-chat_fab {position:fixed; right:32px; bottom:460px; width:72px !important; z-index:1001}
.st-key-chat_fab button {width:72px; height:72px; border-radius:50%; border:none;
  background:linear-gradient(135deg,#0F766E,#14B8A6);
  animation:bob 3s ease-in-out infinite, ring 2s ease-out infinite}
.st-key-chat_fab button p {font-size:34px; line-height:1}
@keyframes bob {50% {transform:translateY(-10px)}}
@keyframes ring {from {box-shadow:0 0 0 0 rgba(20,184,166,.7)}
                 to   {box-shadow:0 0 0 20px rgba(20,184,166,0)}}

/* Chat panel */
.st-key-chat_panel {position:fixed; right:16px; bottom:70px; z-index:1000;
  width:min(420px, calc(100vw - 32px)) !important;
  background:#fff; color:#12302C; padding:14px; border-radius:18px;
  border:2px solid #0F766E; box-shadow:0 12px 32px rgba(0,0,0,.2);
  animation:pop .25s ease-out}
@keyframes pop {from {opacity:0; transform:translateY(20px) scale(.95)}}

@media (max-height:700px) {.st-key-chat_fab {bottom:auto; top:70px}}
@media (prefers-reduced-motion:reduce) {
  .st-key-chat_fab button, .st-key-chat_panel {animation:none}}
</style>""")

# ========== OPEN OR CLOSE THE CHAT ==========
def toggle_chat():
    st.session_state.chat_open = not st.session_state.chat_open

# ========== CHAT WIDGET AND GEMINI AI REPLY ==========
@st.fragment  # only the chat reruns, so the rest of the page stays still
def chat_widget(humour):
    st.button("✖️" if st.session_state.chat_open else "🤖", key="chat_fab",
              on_click=toggle_chat, help="Chat about diabetes")
    if not st.session_state.chat_open:
        st.markdown("""<style>
        .st-key-chat_fab button {
          background:url("https://cdn-icons-png.flaticon.com/512/18355/18355222.png")
          center/80% no-repeat, #fff !important}
        .st-key-chat_fab button p {font-size:0 !important}
        </style>""", unsafe_allow_html=True)
        return

    with st.container(key="chat_panel"):
        st.markdown("**Chat about diabetes**")
        box = st.container(height=230)
        q = st.chat_input("Ask about diabetes")

    with box:
        for role, text in st.session_state.chat:
            st.chat_message(role).write(text)
        if not q:
            return
        st.chat_message("user").write(q)
        try:
            from google import genai
            client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
            prompt = f"""You are a friendly diabetes information assistant.
Answer in simple words. You may use general knowledge and these notes: {NOTES}
Humour level: {humour} out of 10. Never joke about symptoms, test results, risk or anyone's body.
Only discuss diabetes and healthy living. Do not diagnose or suggest medicine doses.
For urgent symptoms, tell the person to get medical help immediately.
Earlier chat: {st.session_state.chat[-6:]}
Question: {q}"""
            with st.spinner("Thinking..."):
                reply = client.models.generate_content(
                    model="gemini-3.1-flash-lite", contents=prompt).text
        except Exception as e:
            st.error(str(e)[:300])
            reply = "AI is unavailable right now. Saved note: " + answer(q)
        st.chat_message("assistant").write(reply)
        st.session_state.chat += [("user", q), ("assistant", reply)]

chat_widget(humour)

# ========== MODEL COMPARISON TABLE ==========
with st.expander("Model comparison"):
    st.dataframe(table, hide_index=True)

# ========== ICON CREDIT ==========
st.caption("[Chatbot icon by littleicon - Flaticon](https://www.flaticon.com/free-icon/happy_18355222)")
