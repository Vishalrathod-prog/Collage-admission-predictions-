import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="College Admission Predictor",
    page_icon="🎓",
    layout="centered"
)

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv("colleges.csv")

# ==========================
# MACHINE LEARNING MODEL
# ==========================

df["Status_Encoded"] = df["Status"].map({
    "Admitted": 1,
    "Not Admitted": 0
})

X = df[["10th Marks", "12th Marks", "Entrance"]]
y = df["Status_Encoded"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
) * 100

# ==========================
# TITLE
# ==========================

st.title("🎓 College Admission Prediction System")
st.markdown("---")

# ==========================
# STUDENT INPUT
# ==========================

st.header("📝 Student Details")

col1, col2 = st.columns(2)

with col1:

    tenth = st.number_input(
        "10th Marks",
        min_value=0.0,
        max_value=100.0,
        value=00.0
    )

    twelfth = st.number_input(
        "12th Marks",
        min_value=0.0,
        max_value=100.0,
        value=00.0
    )

    entrance = st.number_input(
        "Entrance Exam Score",
        min_value=0.0,
        max_value=100.0,
        value=00.0
    )

with col2:

    category = st.selectbox(
        "Category",
        ["General", "OBC", "SC", "ST", "EWS"]
    )

    location = st.selectbox(
        "Location",
        [
            "Ahmedabad",
            "Anand",
            "Gandhinagar",
            "Vadodara",
            "Surat",
            "Rajkot",
            "Nadiad",
            "Vallabh Vidyanagar"
        ]
    )

    preferred_stream = st.selectbox(
        "Preferred Stream",
        [
            "Computer Science Engineering",
            "Information Technology",
            "Mechanical Engineering",
            "Civil Engineering",
            "Electrical Engineering",
            "Electronics Engineering"
        ]
    )

# ==========================
# NEAREST COLLEGES
# ==========================
college_locations = {
    "Ahmedabad": [
        ("Nirma University", "12 km"),
        ("LDCE", "3 km"),
        ("VGEC", "12 km"),
        ("Silver Oak University", "15 km"),
        ("Indus University", "15 km"),
        ("LJ University", "8 km")
    ],

    "Anand": [
        ("BVM", "3 km"),
        ("GCET", "3 km"),
        ("CHARUSAT", "23 km"),
        ("DDU", "22 km")
    ],

    "Gandhinagar": [
        ("PDEU", "10 km"),
        ("DAIICT", "8 km"),
        ("GEC Gandhinagar", "5 km")
    ],

    "Vadodara": [
        ("Parul University", "15 km"),
        ("MSU", "2 km")
    ],

    "Surat": [
        ("SVNIT", "5 km"),
        ("VNSGU", "8 km")
    ],

    "Rajkot": [
        ("Marwadi University", "10 km"),
        ("Atmiya University", "8 km"),
        ("RK University", "12 km")
    ],

    "Nadiad": [
        ("DDU", "2 km"),
        ("BVM", "22 km"),
        ("CHARUSAT", "15 km")
    ],

    "Vallabh Vidyanagar": [
        ("GCET", "1 km"),
        ("BVM", "1 km"),
        ("DDU", "22 km"),
        ("CHARUSAT", "23 km")
    ]
}


# ==========================
# PREDICTION
# ==========================

if st.button("Predict Admission"):

    user_data = pd.DataFrame({
        "10th Marks": [tenth],
        "12th Marks": [twelfth],
        "Entrance": [entrance]
    })

    prediction = model.predict(user_data)[0]

    probability = model.predict_proba(
        user_data
    )[0][1] * 100

    avg_score = (
        tenth +
        twelfth +
        entrance
    ) / 3

    if avg_score >= 95:
        college = "DAIICT"
    elif avg_score >= 90:
        college = "PDEU"
    elif avg_score >= 85:
        college = "Nirma University"
    elif avg_score >= 80:
        college = "DDU"
    elif avg_score >= 75:
        college = "BVM"
    elif avg_score >= 70:
        college = "CHARUSAT"
    elif avg_score >= 65:
        college = "GCET"
    elif avg_score >= 60:
        college = "Parul University"
    else:
        college = "Not Eligible"

    st.markdown("---")

    if prediction == 1:
        st.success("✅ Admission Possible")
    else:
        st.error("❌ Admission Difficult")

    st.subheader("Prediction Result")

    st.write(f"🏫 Recommended College: **{college}**")
    st.write(f"📚 Stream: **{preferred_stream}**")
    st.write(f"🏷 Category: **{category}**")
    st.write(f"📍 Location: **{location}**")

    st.progress(int(probability))

    st.info(
        f"Admission Probability: {probability:.2f}%"
    )

    st.subheader("📍 Nearest Colleges")

    nearby = college_locations.get(location, [])

    for college_name, distance in nearby:
        st.write(
            f"✅ {college_name} ({distance})"
        )

# ==========================
# DASHBOARD
# ==========================

st.markdown("---")
st.header("📊 Analytics Dashboard")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Model Accuracy",
        f"{accuracy:.2f}%"
    )

with col2:
    admitted = len(
        df[df["Status"] == "Admitted"]
    )

    admission_percentage = (
        admitted / len(df)
    ) * 100

    st.metric(
        "Admission %",
        f"{admission_percentage:.2f}%"
    )

# ==========================
# PIE CHART
# ==========================

st.subheader("🥧 Admission Distribution")

status_counts = df["Status"].value_counts()

fig, ax = plt.subplots(figsize=(5, 5))

ax.pie(
    status_counts.values,
    labels=status_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

ax.set_title("Admission Distribution")

st.pyplot(fig)

# ==========================
# FOOTER
# ==========================

st.markdown("---")
st.caption(
    "🎓 College Admission Prediction System"
)