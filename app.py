import streamlit as st
import pandas as pd
import plotly.express as px
import json
import os
import html
import uuid

from groq import Groq
from dotenv import load_dotenv
from pypdf import PdfReader
from datetime import date, datetime, timedelta


# =====================================================
# 1. CONFIGURATION
# =====================================================

load_dotenv()

st.set_page_config(
    page_title="StudyMate AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

DATA_FILE = "studymate_data.json"


# =====================================================
# 2. AI CONNECTION
# =====================================================

def get_ai_response(messages):

    if not API_KEY:
        raise ValueError(
            "Groq API key missing. Check your .env file."
        )

    client = Groq(api_key=API_KEY)

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.5,
        max_completion_tokens=3000
    )

    return response.choices[0].message.content


# =====================================================
# 3. DATA STORAGE
# =====================================================

def load_data():

    default_data = {
        "profile": {},
        "subjects": [],
        "study_plan": []
    }

    if os.path.exists(DATA_FILE):

        try:
            with open(DATA_FILE, "r", encoding="utf-8") as file:
                saved_data = json.load(file)

            if isinstance(saved_data, dict):

                for key, value in default_data.items():
                    saved_data.setdefault(key, value)

                # Add fields required by the current timetable UI
                # to records saved by older versions of StudyMate AI.
                normalized_plan = []

                for session in saved_data.get("study_plan", []):
                    if not isinstance(session, dict):
                        continue

                    session.setdefault("id", str(uuid.uuid4()))
                    session.setdefault("date", str(date.today()))
                    session.setdefault("time", "Not specified")
                    session.setdefault("subject", "Unknown")
                    session.setdefault("topic", "Unknown")
                    session.setdefault("duration", 45)

                    if session.get("status") not in ["Pending", "Completed"]:
                        session["status"] = "Pending"

                    normalized_plan.append(session)

                saved_data["study_plan"] = normalized_plan

                return saved_data

        except (json.JSONDecodeError, OSError):
            st.warning("Could not read saved data.")

    return default_data


def save_data(data):

    with open(DATA_FILE, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


data = load_data()


# =====================================================
# 4. SESSION STATE
# =====================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "quiz_result" not in st.session_state:
    st.session_state.quiz_result = None

if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False

if "quiz_answers" not in st.session_state:
    st.session_state.quiz_answers = {}


# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def get_progress():

    sessions = data.get("study_plan", [])

    total = len(sessions)

    completed = sum(
        1 for session in sessions
        if session.get("status") == "Completed"
    )

    pending = total - completed

    percentage = (
        round((completed / total) * 100)
        if total > 0 else 0
    )

    return total, completed, pending, percentage


def get_subject_progress():

    result = []

    for subject in data["subjects"]:

        subject_name = subject["name"]

        subject_sessions = [
            session
            for session in data.get("study_plan", [])
            if session.get("subject") == subject_name
        ]

        total = len(subject_sessions)

        completed = sum(
            1 for session in subject_sessions
            if session.get("status") == "Completed"
        )

        percentage = (
            round(completed / total * 100)
            if total > 0 else 0
        )

        result.append({
            "Subject": subject_name,
            "Total Sessions": total,
            "Completed": completed,
            "Pending": total - completed,
            "Progress": percentage
        })

    return result


def get_days_until_exam(exam_date):

    try:
        exam = date.fromisoformat(str(exam_date))
        return (exam - date.today()).days

    except (ValueError, TypeError):
        return None


def generate_session_id():

    return str(uuid.uuid4())


# =====================================================
# 6. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background: #F8F7FC;
}

[data-testid="stSidebar"] {
    background: #241B3D;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 35px;
    font-weight: 800;
    color: #35235D;
}

.subtitle {
    color: #827A94;
    font-size: 15px;
}

.welcome-card {
    background: linear-gradient(120deg, #7552C7, #A58AE8);
    padding: 30px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.welcome-card h2,
.welcome-card p {
    color: white;
}

.stat-card {
    background: white;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #ECE8F5;
    box-shadow: 0 4px 15px rgba(50,30,90,0.04);
}

.stat-value {
    color: #35235D;
    font-size: 29px;
    font-weight: bold;
}

div.stButton > button {
    background: #7552C7;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
}

div.stButton > button:hover {
    background: #5B3BA8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 7. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("# 📚 StudyMate AI")

    st.caption("YOUR PERSONAL AI STUDY PARTNER")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "👤 My Profile",
            "📚 My Subjects",
            "📄 Syllabus Analyzer",
            "📅 AI Study Planner",
            "🤖 AI Study Assistant",
            "📝 Smart Quiz",
            "📊 My Progress",
            "🔄 Revision Center",
            "🧠 Performance Analyzer"
        ]
    )

    st.markdown("---")

    st.markdown("### ✨ Study Motivation")

    st.write(
        "Small steps every day lead to big results."
    )

    st.markdown("---")

    if API_KEY:
        st.success("AI Connected")
    else:
        st.warning("AI Not Connected")

    st.caption("StudyMate AI v3.0")


# =====================================================
# 8. DASHBOARD
# =====================================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="main-title">Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Your personal learning overview</div>',
        unsafe_allow_html=True
    )

    student_name = html.escape(
        str(data["profile"].get("name", "Student"))
    )

    st.markdown(f"""
    <div class="welcome-card">
        <h2>Welcome, {student_name}! 👋</h2>
        <p>
        Your intelligent study companion is ready to help you
        organize your learning, manage your time and achieve
        your academic goals.
        </p>
        <b>Learn smarter. Stay organized. Achieve more.</b>
    </div>
    """, unsafe_allow_html=True)

    total_subjects = len(data["subjects"])

    total_topics = sum(
        len(subject.get("topics", []))
        for subject in data["subjects"]
    )

    total, completed, pending, percentage = get_progress()

    col1, col2, col3, col4 = st.columns(4)

    stats = [
        ("📚", "Total Subjects", total_subjects),
        ("📖", "Total Topics", total_topics),
        ("✅", "Completed Sessions", completed),
        ("📈", "Study Progress", f"{percentage}%")
    ]

    for col, stat in zip(
        [col1, col2, col3, col4],
        stats
    ):

        with col:

            st.markdown(f"""
            <div class="stat-card">
                <div>{stat[0]} {stat[1]}</div>
                <div class="stat-value">{stat[2]}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")

    left, right = st.columns([1.5, 1])

    with left:

        st.markdown("### 📚 Your Subjects")

        if data["subjects"]:

            subject_table = pd.DataFrame([
                {
                    "Subject": s["name"],
                    "Difficulty": s["difficulty"],
                    "Exam Date": s["exam_date"],
                    "Topics": len(s["topics"])
                }
                for s in data["subjects"]
            ])

            st.dataframe(
                subject_table,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("Add subjects to get started.")

    with right:

        st.markdown("### 🎯 Study Overview")

        if total > 0:

            fig = px.pie(
                values=[completed, pending],
                names=["Completed", "Pending"],
                hole=0.7
            )

            fig.update_layout(height=260)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info("Generate a study timetable to view progress.")

    st.markdown("---")

    st.markdown("### 🤖 AI Recommendations")

    r1, r2, r3 = st.columns(3)

    with r1:
        st.info("📌 Add your subjects and syllabus.")

    with r2:
        st.success("✨ Generate your AI study timetable.")

    with r3:
        st.warning("🔄 Revise regularly.")


# =====================================================
# 9. STUDENT PROFILE
# =====================================================

elif page == "👤 My Profile":

    st.title("👤 My Profile")

    profile = data["profile"]

    departments = [
        "CSE", "IT", "ECE", "EEE",
        "AI & DS", "Mechanical", "Civil", "Other"
    ]

    years = [
        "First Year",
        "Second Year",
        "Third Year",
        "Fourth Year"
    ]

    times = [
        "Morning",
        "Afternoon",
        "Evening",
        "Night"
    ]

    with st.form("profile_form"):

        name = st.text_input(
            "Full Name",
            value=profile.get("name", "")
        )

        email = st.text_input(
            "Email Address",
            value=profile.get("email", "")
        )

        college = st.text_input(
            "College Name",
            value=profile.get("college", "")
        )

        department = st.selectbox(
            "Department",
            departments,
            index=departments.index(
                profile.get("department", "CSE")
            ) if profile.get("department", "CSE") in departments else 0
        )

        year = st.selectbox(
            "Academic Year",
            years,
            index=years.index(
                profile.get("year", "Second Year")
            ) if profile.get("year", "Second Year") in years else 1
        )

        hours = st.slider(
            "Daily Available Study Hours",
            1,
            12,
            value=max(
                1,
                min(12, int(profile.get("hours", 4)))
            )
        )

        preferred_time = st.selectbox(
            "Preferred Study Time",
            times,
            index=times.index(
                profile.get("preferred_time", "Evening")
            ) if profile.get("preferred_time", "Evening") in times else 2
        )

        submitted = st.form_submit_button("💾 Save Profile")

        if submitted:

            if not name.strip() or not email.strip():

                st.error("Enter your name and email.")

            else:

                data["profile"] = {
                    "name": name.strip(),
                    "email": email.strip(),
                    "college": college.strip(),
                    "department": department,
                    "year": year,
                    "hours": hours,
                    "preferred_time": preferred_time
                }

                save_data(data)

                st.success("Profile saved successfully!")

                st.rerun()


# =====================================================
# 10. SUBJECT MANAGEMENT
# =====================================================

elif page == "📚 My Subjects":

    st.title("📚 My Subjects")

    st.write("Manage your subjects and syllabus.")

    with st.form("subject_form"):

        subject = st.text_input("Subject Name")

        difficulty = st.selectbox(
            "Difficulty",
            ["Easy", "Medium", "Hard"]
        )

        exam_date = st.date_input(
            "Exam Date",
            min_value=date.today()
        )

        topics = st.text_area(
            "Topics (one topic per line)"
        )

        submitted = st.form_submit_button("Add Subject")

        if submitted:

            if not subject.strip():

                st.error("Enter a subject name.")

            elif any(
                s["name"].lower() == subject.strip().lower()
                for s in data["subjects"]
            ):

                st.warning("Subject already exists.")

            else:

                data["subjects"].append({
                    "name": subject.strip(),
                    "difficulty": difficulty,
                    "exam_date": str(exam_date),
                    "topics": [
                        t.strip()
                        for t in topics.split("\n")
                        if t.strip()
                    ]
                })

                save_data(data)

                st.success("Subject added!")

                st.rerun()

    st.markdown("---")

    st.subheader("Your Subjects")

    for index, subject in enumerate(data["subjects"]):

        with st.expander(subject["name"]):

            st.write("Difficulty:", subject["difficulty"])

            st.write("Exam:", subject["exam_date"])

            for topic in subject["topics"]:
                st.write("•", topic)

            if st.button(
                "Delete Subject",
                key=f"delete_subject_{index}"
            ):

                subject_name = subject["name"]

                data["subjects"].pop(index)

                data["study_plan"] = [
                    session
                    for session in data["study_plan"]
                    if session.get("subject") != subject_name
                ]

                save_data(data)

                st.rerun()


# =====================================================
# 11. AI SYLLABUS ANALYZER
# =====================================================

elif page == "📄 Syllabus Analyzer":

    st.title("📄 AI Syllabus Analyzer")

    st.write(
        "Upload your syllabus PDF and let AI analyze your topics."
    )

    uploaded_file = st.file_uploader(
        "Upload Syllabus PDF",
        type=["pdf"]
    )

    if uploaded_file:

        st.success(f"Uploaded: {uploaded_file.name}")

        if st.button("🤖 Analyze Syllabus"):

            if not API_KEY:

                st.error("Configure your Groq API key first.")

            else:

                try:

                    with st.spinner("AI is analyzing your syllabus..."):

                        reader = PdfReader(uploaded_file)

                        if reader.is_encrypted:
                            raise ValueError(
                                "This PDF is password protected."
                            )

                        extracted_text = ""

                        for page_number, pdf_page in enumerate(
                            reader.pages
                        ):

                            if page_number >= 20:
                                break

                            extracted_text += (
                                pdf_page.extract_text() or ""
                            ) + "\n"

                        if not extracted_text.strip():

                            st.error(
                                "No readable text found in this PDF. "
                                "It may be a scanned document."
                            )

                        else:

                            extracted_text = extracted_text[:18000]

                            prompt = f"""
You are an expert academic syllabus analyzer.

Analyze the following student syllabus.

Return ONLY valid JSON using this structure:

{{
    "subject_name": "Subject name",
    "units": [
        {{
            "unit_name": "Unit 1",
            "topics": [
                {{
                    "topic_name": "Topic name",
                    "difficulty": "Easy"
                }}
            ]
        }}
    ],
    "priority_topics": [
        "Important topic 1"
    ],
    "study_recommendations": [
        "Recommendation 1"
    ]
}}

Rules:
- Extract only topics present in the syllabus.
- Do not invent units or topics.
- Difficulty must be Easy, Medium, or Hard.
- Give realistic study recommendations.
- If subject name is unclear, use Unknown.

SYLLABUS:

{extracted_text}
"""

                            result = get_ai_response([
                                {
                                    "role": "system",
                                    "content": (
                                        "You are an academic syllabus "
                                        "analysis assistant. Return "
                                        "valid JSON only."
                                    )
                                },
                                {
                                    "role": "user",
                                    "content": prompt
                                }
                            ])

                            result = result.strip()

                            if result.startswith("```"):

                                result = result.replace(
                                    "```json", ""
                                ).replace("```", "").strip()

                            analysis = json.loads(result)

                            st.session_state.analysis_result = analysis

                            st.success(
                                "Syllabus analyzed successfully!"
                            )

                except json.JSONDecodeError:

                    st.error(
                        "AI returned an invalid format. Please try again."
                    )

                except Exception as e:

                    st.error(f"Analysis failed: {e}")

    analysis = st.session_state.analysis_result

    if analysis:

        st.markdown("---")

        st.subheader(
            f"📚 {analysis.get('subject_name', 'Analyzed Subject')}"
        )

        for unit in analysis.get("units", []):

            with st.expander(
                unit.get("unit_name", "Unit")
            ):

                for topic in unit.get("topics", []):

                    st.write(
                        f"• {topic.get('topic_name', 'Topic')} "
                        f"— {topic.get('difficulty', 'Medium')}"
                    )

        st.markdown("### ⭐ Priority Topics")

        for topic in analysis.get("priority_topics", []):
            st.write("📌", topic)

        st.markdown("### 💡 Study Recommendations")

        for recommendation in analysis.get(
            "study_recommendations", []
        ):

            st.write("✨", recommendation)

        st.markdown("---")

        st.subheader("Save Analyzed Subject")

        save_exam_date = st.date_input(
            "Exam Date",
            min_value=date.today(),
            key="analysis_exam_date"
        )

        if st.button("💾 Save to My Subjects"):

            subject_name = analysis.get(
                "subject_name",
                "Analyzed Subject"
            )

            all_topics = []

            for unit in analysis.get("units", []):

                unit_name = unit.get("unit_name", "Unit")

                for topic in unit.get("topics", []):

                    topic_name = topic.get("topic_name", "")

                    if topic_name:

                        all_topics.append(
                            f"{unit_name}: {topic_name}"
                        )

            if not all_topics:

                st.warning("No topics were extracted to save.")

            elif any(
                s["name"].lower() == subject_name.lower()
                for s in data["subjects"]
            ):

                st.warning(
                    "This subject already exists in My Subjects."
                )

            else:

                data["subjects"].append({
                    "name": subject_name,
                    "difficulty": "Medium",
                    "exam_date": str(save_exam_date),
                    "topics": all_topics
                })

                save_data(data)

                st.success(
                    "Analyzed syllabus saved to My Subjects!"
                )

                st.rerun()


# =====================================================
# 12. AI STUDY PLANNER
# =====================================================

elif page == "📅 AI Study Planner":

    st.title("📅 AI Study Planner")

    st.write(
        "Create a personalized timetable based on your subjects, "
        "exam dates and available study hours."
    )

    if not data["subjects"]:

        st.warning("Add subjects before creating your study plan.")

    else:

        st.markdown("### 📚 Your Registered Subjects")

        for subject in data["subjects"]:

            days = get_days_until_exam(subject["exam_date"])

            st.write(
                f"**{subject['name']}** | "
                f"{subject['difficulty']} | "
                f"Exam: {subject['exam_date']} | "
                f"Topics: {len(subject['topics'])} | "
                f"Days left: {days if days is not None else 'Unknown'}"
            )

        st.markdown("---")

        st.subheader("⚙️ Timetable Settings")

        col1, col2, col3 = st.columns(3)

        with col1:

            plan_days = st.selectbox(
                "Plan Duration",
                [7, 14, 21, 30]
            )

        with col2:

            session_minutes = st.selectbox(
                "Session Duration",
                [30, 45, 60]
            )

        with col3:

            hours_per_day = st.number_input(
                "Study Hours Per Day",
                min_value=1,
                max_value=12,
                value=int(data["profile"].get("hours", 4))
            )

        preferred_time = data["profile"].get(
            "preferred_time",
            "Evening"
        )

        start_times = {
            "Morning": 8,
            "Afternoon": 13,
            "Evening": 17,
            "Night": 19
        }

        st.info(
            f"Preferred study time: {preferred_time}"
        )

        if st.button("✨ Generate AI Study Timetable"):

            all_topics = []

            for subject in data["subjects"]:

                days_left = get_days_until_exam(
                    subject["exam_date"]
                )

                if days_left is not None and days_left < 0:
                    continue

                for topic in subject.get("topics", []):

                    all_topics.append({
                        "subject": subject["name"],
                        "topic": topic,
                        "difficulty": subject["difficulty"],
                        "exam_date": subject["exam_date"],
                        "days_left": days_left
                    })

            if not all_topics:

                st.warning(
                    "No available topics found. Check your exam dates."
                )

            else:

                priority = {
                    "Hard": 0,
                    "Medium": 1,
                    "Easy": 2
                }

                all_topics.sort(
                    key=lambda item: (
                        item["days_left"]
                        if item["days_left"] is not None
                        else 9999,
                        priority.get(item["difficulty"], 1)
                    )
                )

                sessions_per_day = max(
                    1,
                    min(
                        6,
                        int(hours_per_day * 60 / (session_minutes + 15))
                    )
                )

                current_time = start_times.get(
                    preferred_time,
                    17
                )

                new_plan = []

                topic_index = 0

                for day_number in range(plan_days):

                    study_date = date.today() + timedelta(
                        days=day_number
                    )

                    daily_count = 0

                    while (
                        topic_index < len(all_topics)
                        and daily_count < sessions_per_day
                    ):

                        item = all_topics[topic_index]

                        exam = date.fromisoformat(
                            item["exam_date"]
                        )

                        if study_date > exam:
                            topic_index += 1
                            continue

                        start_hour = (
                            current_time
                            + daily_count * (session_minutes + 15) // 60
                        )

                        start_minute = (
                            daily_count * (session_minutes + 15)
                        ) % 60

                        session_start = (
                            f"{start_hour % 24:02d}:"
                            f"{start_minute:02d}"
                        )

                        new_plan.append({
                            "id": generate_session_id(),
                            "date": str(study_date),
                            "time": session_start,
                            "subject": item["subject"],
                            "topic": item["topic"],
                            "duration": session_minutes,
                            "status": "Pending"
                        })

                        topic_index += 1
                        daily_count += 1

                data["study_plan"] = new_plan

                save_data(data)

                st.success(
                    f"Your timetable has been generated! "
                    f"{len(new_plan)} sessions created."
                )

                if topic_index < len(all_topics):

                    st.warning(
                        "Some topics could not fit within the selected "
                        "duration and daily study hours."
                    )

                st.rerun()

        # DISPLAY TIMETABLE

        st.markdown("---")

        st.subheader("📅 Your Study Timetable")

        if data["study_plan"]:

            plan_df = pd.DataFrame(data["study_plan"])

            st.dataframe(
                plan_df[
                    [
                        "date",
                        "time",
                        "subject",
                        "topic",
                        "duration",
                        "status"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

            total, completed, pending, percentage = get_progress()

            st.markdown("### 📈 Timetable Progress")

            st.progress(percentage / 100)

            st.write(
                f"{completed} completed out of {total} sessions "
                f"({percentage}%)"
            )

            st.markdown("---")

            st.subheader("Update Session Status")

            session_options = {
                (
                    f"{s['date']} | {s['subject']} | {s['topic']}"
                ): s["id"]
                for s in data["study_plan"]
            }

            selected_session = st.selectbox(
                "Select a study session",
                list(session_options.keys())
            )

            selected_id = session_options[selected_session]

            current_session = next(
                s for s in data["study_plan"]
                if s["id"] == selected_id
            )

            status_options = [
                "Pending",
                "Completed"
            ]

            selected_status = st.selectbox(
                "Update Status",
                status_options,
                index=status_options.index(
                    current_session.get("status", "Pending")
                )
            )

            if st.button("💾 Update Progress"):

                for session in data["study_plan"]:

                    if session["id"] == selected_id:

                        session["status"] = selected_status

                save_data(data)

                st.success("Progress updated!")

                st.rerun()

            if st.button("🗑️ Delete Study Timetable"):

                data["study_plan"] = []

                save_data(data)

                st.rerun()

        else:

            st.info(
                "No timetable available. Generate your study plan first."
            )


# =====================================================
# 13. AI STUDY ASSISTANT
# =====================================================

elif page == "🤖 AI Study Assistant":

    st.title("🤖 AI Study Assistant")

    st.write(
        "Ask questions and get personalized academic assistance."
    )

    if not API_KEY:

        st.error(
            "Groq API key is missing. Check your .env file."
        )

    else:

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input(
            "Ask anything about your studies..."
        )

        if question:

            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            system_prompt = f"""
You are StudyMate AI, a friendly academic tutor.

Student profile:
{json.dumps(data['profile'], ensure_ascii=False)}

Student subjects:
{json.dumps(data['subjects'], ensure_ascii=False)}

Responsibilities:

1. Explain concepts in simple English.
2. Give examples when needed.
3. Help with programming concepts.
4. Generate practice questions.
5. Provide exam preparation guidance.
6. Focus on registered syllabus when relevant.
7. Give clear, structured answers.
8. Do not invent syllabus information.
9. Encourage independent learning.
"""

            messages = [
                {
                    "role": "system",
                    "content": system_prompt
                }
            ]

            messages.extend(
                st.session_state.chat_history[-12:]
            )

            with st.chat_message("assistant"):

                with st.spinner("StudyMate AI is thinking..."):

                    try:

                        answer = get_ai_response(messages)

                        st.markdown(answer)

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer
                        })

                    except Exception as e:

                        st.error(f"AI Error: {e}")

        if st.button("🗑️ Clear Chat"):

            st.session_state.chat_history = []

            st.rerun()


# =====================================================
# 14. SMART QUIZ
# =====================================================

elif page == "📝 Smart Quiz":

    st.title("📝 Smart Quiz Generator")

    st.write(
        "Generate a quiz, answer the questions yourself, "
        "and get instant feedback after submitting."
    )

    topic = st.text_input(
        "Enter a topic",
        placeholder="Example: Python Data Structures"
    )

    difficulty = st.selectbox(
        "Select Difficulty",
        ["Easy", "Medium", "Hard"]
    )

    if st.button("✨ Generate Quiz"):

        if not topic.strip():

            st.warning("Enter a topic before generating the quiz.")

        elif not API_KEY:

            st.error("Configure your Groq API key in the .env file.")

        else:

            try:

                with st.spinner("Generating your questions..."):

                    quiz_prompt = f"""
Create exactly five multiple-choice questions about: {topic.strip()}.
Difficulty: {difficulty}.

IMPORTANT:
- Return ONLY valid JSON. Do not use Markdown fences.
- Do NOT reveal the correct answers outside the JSON.
- Each question must have exactly four options.
- Only one option must be correct for each question.
- Questions must be clear, accurate, and suitable for the requested difficulty.
- Include a short explanation for the correct answer.

Use exactly this JSON structure:
{{
  "title": "Quiz title",
  "questions": [
    {{
      "question": "Question text",
      "options": [
        "Option A",
        "Option B",
        "Option C",
        "Option D"
      ],
      "correct_answer": "Exact text of the correct option",
      "explanation": "Short explanation of why this answer is correct"
    }}
  ]
}}
"""

                    raw_quiz = get_ai_response([
                        {
                            "role": "system",
                            "content": (
                                "You are an accurate academic quiz generator. "
                                "Return valid JSON only and follow the requested schema."
                            )
                        },
                        {
                            "role": "user",
                            "content": quiz_prompt
                        }
                    ])

                    raw_quiz = raw_quiz.strip()

                    if raw_quiz.startswith("```"):

                        raw_quiz = re.sub(
                            r"^```(?:json)?\s*",
                            "",
                            raw_quiz,
                            flags=re.IGNORECASE
                        )

                        raw_quiz = re.sub(r"\s*```$", "", raw_quiz)

                    quiz_data = json.loads(raw_quiz)

                    questions = quiz_data.get("questions", [])

                    if len(questions) != 5:
                        raise ValueError(
                            "AI did not generate exactly five questions. Please try again."
                        )

                    for question in questions:

                        options = question.get("options", [])
                        correct_answer = question.get("correct_answer")

                        if (
                            len(options) != 4
                            or correct_answer not in options
                            or not question.get("question")
                        ):
                            raise ValueError(
                                "The generated quiz format is invalid. Please generate again."
                            )

                    st.session_state.quiz_result = quiz_data
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_answers = {}

            except json.JSONDecodeError:

                st.error(
                    "The AI returned an invalid quiz format. Please click Generate Quiz again."
                )

            except Exception as e:

                st.error(f"Quiz generation failed: {e}")

    quiz_data = st.session_state.get("quiz_result")

    if quiz_data:

        st.markdown("---")
        st.subheader(quiz_data.get("title", "Your Quiz"))

        if not st.session_state.get("quiz_submitted", False):

            st.info(
                "Answer all five questions. The correct answers will be shown "
                "only after you submit."
            )

            with st.form("answer_quiz_form"):

                selected_answers = {}

                for index, question in enumerate(
                    quiz_data["questions"], start=1
                ):

                    st.markdown(f"### Question {index}")
                    st.write(question["question"])

                    selected_answers[str(index)] = st.radio(
                        "Choose your answer:",
                        question["options"],
                        index=None,
                        key=f"quiz_answer_{index}"
                    )

                    st.markdown("---")

                submitted = st.form_submit_button("📩 Submit Answers")

                if submitted:

                    unanswered = [
                        number
                        for number, answer in selected_answers.items()
                        if answer is None
                    ]

                    if unanswered:

                        st.warning(
                            "Please answer all questions before submitting."
                        )

                    else:

                        st.session_state.quiz_answers = selected_answers
                        st.session_state.quiz_submitted = True
                        st.rerun()

        else:

            answers = st.session_state.get("quiz_answers", {})
            score = 0

            for index, question in enumerate(
                quiz_data["questions"], start=1
            ):

                user_answer = answers.get(str(index))
                correct_answer = question["correct_answer"]
                is_correct = user_answer == correct_answer

                if is_correct:
                    score += 1

                st.markdown(f"### Question {index}")
                st.write(question["question"])
                st.write(f"**Your answer:** {user_answer}")

                if is_correct:

                    st.success("✅ Correct!")

                else:

                    st.error("❌ Wrong!")

                    st.info(
                        f"**Correct answer:** {correct_answer}"
                    )

                explanation = question.get("explanation", "").strip()

                if explanation:
                    st.caption(f"Explanation: {explanation}")

                st.markdown("---")

            percentage = round((score / len(quiz_data["questions"])) * 100)

            st.subheader("📊 Your Quiz Result")

            result_col1, result_col2 = st.columns(2)

            result_col1.metric(
                "Correct Answers",
                f"{score}/{len(quiz_data['questions'])}"
            )

            result_col2.metric(
                "Score",
                f"{percentage}%"
            )

            st.progress(percentage / 100)

            if score == len(quiz_data["questions"]):
                st.success("Excellent! You answered every question correctly.")
            elif score >= 3:
                st.success("Good work! Review the explanations to improve further.")
            else:
                st.info("Keep practising. Review the correct answers and try again.")

            if st.button("🔄 Generate Another Quiz"):

                st.session_state.quiz_result = None
                st.session_state.quiz_submitted = False
                st.session_state.quiz_answers = {}
                st.rerun()


# =====================================================
# 15. MY PROGRESS
# =====================================================

elif page == "📊 My Progress":

    st.title("📊 My Learning Progress")

    total, completed, pending, percentage = get_progress()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Sessions", total)

    col2.metric("Completed", completed)

    col3.metric("Pending", pending)

    st.markdown("### Overall Progress")

    st.progress(percentage / 100)

    st.write(f"Your overall completion: {percentage}%")

    if data["study_plan"]:

        subject_progress = get_subject_progress()

        progress_df = pd.DataFrame(subject_progress)

        st.markdown("---")

        st.subheader("📚 Subject-wise Performance")

        st.dataframe(
            progress_df,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            progress_df,
            x="Subject",
            y="Progress",
            color="Subject",
            title="Subject-wise Study Completion",
            range_y=[0, 100]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "Generate a study timetable and update session statuses "
            "to track your progress."
        )


# =====================================================
# 16. REVISION CENTER
# =====================================================

elif page == "🔄 Revision Center":

    st.title("🔄 Smart Revision Center")

    st.write(
        "Review your registered subjects and topics."
    )

    if data["subjects"]:

        for subject in data["subjects"]:

            with st.expander(subject["name"]):

                st.write(
                    f"Difficulty: {subject['difficulty']}"
                )

                for topic in subject["topics"]:

                    st.write("📖", topic)

    else:

        st.warning("Add subjects to start revising.")

    st.markdown("---")

    st.subheader("🔁 Pending Study Sessions")

    pending_sessions = [
        session
        for session in data["study_plan"]
        if session.get("status") == "Pending"
    ]

    if pending_sessions:

        for session in pending_sessions:

            st.info(
                f"📚 {session['subject']} - {session['topic']} "
                f"| {session['date']}"
            )

    else:

        st.success("No pending revision sessions!")


# =====================================================
# 17. AI STUDY PERFORMANCE ANALYZER
# =====================================================

elif page == "🧠 Performance Analyzer":

    st.title("🧠 AI Study Performance Analyzer")

    st.write(
        "Analyze your study habits, identify improvement areas "
        "and receive personalized recommendations."
    )

    total, completed, pending, percentage = get_progress()

    st.markdown("### 📊 Your Current Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Sessions",
        total
    )

    col2.metric(
        "Completed Sessions",
        completed
    )

    col3.metric(
        "Pending Sessions",
        pending
    )

    col4.metric(
        "Completion Rate",
        f"{percentage}%"
    )

    st.progress(percentage / 100)

    st.markdown("---")

    st.subheader("📚 Subject-wise Analysis")

    subject_progress = get_subject_progress()

    if subject_progress:

        progress_df = pd.DataFrame(subject_progress)

        st.dataframe(
            progress_df,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            progress_df,
            x="Subject",
            y="Progress",
            color="Subject",
            title="Your Subject-wise Performance",
            range_y=[0, 100]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "Add subjects to start analyzing your performance."
        )

    st.markdown("---")

    st.subheader("🤖 Generate AI Performance Report")

    if not data["subjects"]:

        st.warning(
            "Please add subjects before generating your report."
        )

    elif not API_KEY:

        st.error(
            "Groq API key is missing. Configure your .env file."
        )

    elif st.button("✨ Analyze My Study Performance"):

        try:

            with st.spinner(
                "AI is analyzing your study performance..."
            ):

                performance_data = {
                    "student_profile": data["profile"],
                    "subjects": data["subjects"],
                    "study_statistics": {
                        "total_sessions": total,
                        "completed_sessions": completed,
                        "pending_sessions": pending,
                        "completion_percentage": percentage
                    },
                    "subject_wise_progress": subject_progress
                }

                prompt = f"""
Analyze the following student's academic study performance.

STUDENT DATA:

{json.dumps(performance_data, indent=2, ensure_ascii=False)}

Prepare a personalized performance report using these sections:

1. Overall Performance:
Explain the student's current study progress.

2. Subject-wise Analysis:
Discuss the progress of each registered subject.
Identify subjects that need more attention based on the available data.

3. Strengths:
Identify positive study patterns supported by the data.

4. Areas for Improvement:
Mention realistic areas where the student can improve.

5. Personalized Recommendations:
Give five practical study recommendations.

6. Tomorrow's Study Plan:
Suggest a simple study plan using the student's registered subjects
and available daily study hours.

IMPORTANT:
- Use only the supplied student data.
- Do not invent marks, grades or examination results.
- If there are no completed sessions, clearly mention that.
- Do not claim that the student has mastered a topic.
- Use simple, encouraging language.
- Make the report clear and structured.
"""

                report = get_ai_response([
                    {
                        "role": "system",
                        "content": (
                            "You are an intelligent academic "
                            "performance analysis assistant. "
                            "Analyze student data carefully and "
                            "give realistic recommendations."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ])

                st.session_state.performance_report = report

        except Exception as e:

            st.error(
                f"Performance analysis failed: {e}"
            )

    if st.session_state.get("performance_report"):

        st.markdown("---")

        st.subheader("📋 Your AI Performance Report")

        st.markdown(
            st.session_state.performance_report
        )

        st.download_button(
            "📥 Download Performance Report",
            data=st.session_state.performance_report,
            file_name="StudyMate_Performance_Report.txt",
            mime="text/plain"
        )


# =====================================================
# 18. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    "<center style='color:#827A94;'>"
    "Made with 💜 StudyMate AI | Your Intelligent Study Partner"
    "</center>",
    unsafe_allow_html=True
)