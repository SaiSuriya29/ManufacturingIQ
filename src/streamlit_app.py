
import streamlit as st
import requests
import uuid


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ManufacturingIQ",
    page_icon="🏭",
    layout="wide"
)


# --------------------------------------------------
# 2. API CONFIGURATION
# --------------------------------------------------

#API_URL = "http://127.0.0.1:8004/ask"
API_URL = "http://backend:8004/ask"


# --------------------------------------------------
# 3. SESSION STATE
# --------------------------------------------------

if "manufacturingiq_thread_id" not in st.session_state:

    st.session_state.manufacturingiq_thread_id = str(
        uuid.uuid4()
    )


if "messages" not in st.session_state:

    st.session_state.messages = []


# --------------------------------------------------
# 4. PAGE HEADER
# --------------------------------------------------

st.title("🏭 ManufacturingIQ")

st.caption(
    "AI-powered Manufacturing Quality Assistant"
)

st.divider()


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("ManufacturingIQ")

    st.write(
        "An AI assistant for manufacturing defect "
        "analysis, troubleshooting and technical "
        "document-based recommendations."
    )

    st.divider()

    # Start a new conversation

    if st.button(
        "➕ New Conversation",
        use_container_width=True
    ):

        st.session_state.manufacturingiq_thread_id = str(
            uuid.uuid4()
        )

        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.subheader("System Architecture")

    st.write("🧠 LangGraph - AI Workflow")
    st.write("📚 RAG - Knowledge Retrieval")
    st.write("🔎 Hybrid Search - BM25 + Vector Search")
    st.write("🔁 Query Rewriting - Conversation Context")
    st.write("⚡ FastAPI - Backend")

    st.divider()

    st.subheader("Supported Defects")

    st.write("- Short Shot")
    st.write("- Flash")
    st.write("- Sink Marks")
    st.write("- Weld Lines")
    st.write("- Burn Marks")
    st.write("- Warpage")


# --------------------------------------------------
# 6. DISPLAY ANSWER DETAILS
# --------------------------------------------------

def display_answer_details(data):

    # ----------------------------------------------
    # PROBLEM UNDERSTANDING
    # ----------------------------------------------

    with st.expander("1. Problem Understanding"):

        st.markdown(
            data.get(
                "problem_understanding",
                "No problem understanding available."
            )
        )

    # ----------------------------------------------
    # RETRIEVAL QUERY
    # ----------------------------------------------

    with st.expander("2. Rewritten Retrieval Question"):

        st.write(
            data.get(
                "retrieval_query",
                "Not available."
            )
        )

    # ----------------------------------------------
    # SUPPORTING EVIDENCE
    # ----------------------------------------------

    with st.expander("3. Supporting Evidence"):

        evidence_summary = data.get(
            "evidence_summary",
            []
        )

        if evidence_summary:

            for item in evidence_summary:

                st.markdown(
                    f"**{item['evidence_id']} - "
                    f"{item['document_name']}**"
                )

                st.write(
                    "Page:",
                    item["page"]
                )

                st.write(
                    "Retrieval Score:",
                    round(
                        item["retrieval_score"],
                        4
                    )
                )

                st.divider()

        else:

            st.info("No evidence summary available.")

    # ----------------------------------------------
    # RETRIEVED DOCUMENT DETAILS
    # ----------------------------------------------

    with st.expander("4. Retrieved Document Details"):

        retrieved_evidence = data.get(
            "retrieved_evidence",
            []
        )

        if retrieved_evidence:

            for item in retrieved_evidence:

                st.markdown(
                    f"**{item['evidence_id']} - "
                    f"{item['source'].split('/')[-1]}**"
                )

                st.write(
                    "Page:",
                    item["page"]
                )

                st.write(
                    "Retrieval Score:",
                    round(
                        item["retrieval_score"],
                        4
                    )
                )

                st.markdown("**Retrieved Content**")

                st.write(item["content"])

                st.divider()

        else:

            st.info(
                "No retrieved document details available."
            )


# --------------------------------------------------
# 7. DISPLAY PREVIOUS CHAT MESSAGES
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display evidence details for assistant messages

        if message["role"] == "assistant":

            if "data" in message:

                display_answer_details(
                    message["data"]
                )


# --------------------------------------------------
# 8. CHAT INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask a manufacturing question or follow up..."
)


# --------------------------------------------------
# 9. PROCESS NEW QUESTION
# --------------------------------------------------

if question:

    # Display and store user question

    st.session_state.messages.append({

        "role": "user",
        "content": question

    })

    with st.chat_message("user"):

        st.markdown(question)

    # ----------------------------------------------
    # SEND QUESTION TO FASTAPI
    # ----------------------------------------------

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Analysing the problem and retrieving evidence..."
            ):

                response = requests.post(

                    API_URL,

                    json={

                        "question": question,

                        "thread_id": (
                            st.session_state.manufacturingiq_thread_id
                        )

                    },

                    timeout=300

                )

            if response.status_code == 200:

                data = response.json()

                if data.get("status") == "success":

                    answer = data.get(
                        "answer",
                        "No answer generated."
                    )

                    st.markdown(answer)

                    display_answer_details(data)

                    # Store assistant response

                    st.session_state.messages.append({

                        "role": "assistant",
                        "content": answer,
                        "data": data

                    })

                else:

                    error_message = data.get(
                        "message",
                        "The backend could not process the question."
                    )

                    st.error(error_message)

                    st.session_state.messages.append({

                        "role": "assistant",
                        "content": f"Error: {error_message}"

                    })

            else:

                error_message = (
                    f"API Error: {response.status_code}"
                )

                st.error(error_message)

                st.session_state.messages.append({

                    "role": "assistant",
                    "content": error_message

                })

        except requests.exceptions.ConnectionError:

            error_message = (
                "Cannot connect to the ManufacturingIQ backend. "
                "Please make sure FastAPI is running on port 8004."
            )

            st.error(error_message)

            st.session_state.messages.append({

                "role": "assistant",
                "content": error_message

            })

        except requests.exceptions.Timeout:

            error_message = (
                "The request timed out. Please try again."
            )

            st.error(error_message)

            st.session_state.messages.append({

                "role": "assistant",
                "content": error_message

            })

        except Exception as e:

            error_message = f"Unexpected error: {str(e)}"

            st.error(error_message)

            st.session_state.messages.append({

                "role": "assistant",
                "content": error_message

            })


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "ManufacturingIQ | AI-powered Manufacturing Quality Assistant"
)
