# RAG-Based Semester Course Advisor

A Retrieval-Augmented Generation (RAG) system that recommends which courses a student should register for next semester. It is built for the **Intelligent Systems** program at the Faculty of Computers and Data Science, Alexandria University, using the official credit-hour bylaw as its knowledge base.

Every recommendation is checked by explicit Python rules (prerequisites, credit limits, levels, probation, elective slots) and shown together with the bylaw pages that support it. When the bylaw does not give a detail, the system flags it instead of inventing an answer.


## Features

- **Searchable knowledge base:** the Arabic/English bylaw PDF is parsed, chunked and embedded (multilingual-e5-small) into a FAISS index. Each chunk keeps its source file, page and section.
- **Study-plan parser:** reads the Intelligent Systems plan into a course table (credits, prerequisites, level, semester) and elective slots, then validates every semester's credit total against the PDF.
- **Rule checking in Python:** prerequisites, credit load, levels, academic probation and elective slots (see the table below).
- **Recommendations with evidence:** accepted and rejected courses, reasons tied to the student's interests, total credits, and source pages for every course.
- **Hybrid chatbot:** Qwen2.5-0.5B-Instruct explains the results. Questions such as "Can I take X?" or "Can I register 30 credits?" are answered by Python from the rule results, so the language model never makes the decision.

## How it works

1. **Parse** the selected bylaw pages (20 of 67) with PyMuPDF.
2. **Chunk** them: course descriptions per course code, study plan and rules per page, with overlap (74 chunks).
3. **Embed and index** the chunks (384-dimension vectors, cosine similarity with FAISS).
4. **Parse the study plan** into courses, prerequisites and elective slots, and validate the credit totals.
5. **Check the student** (`check_student`): level, credit limit, requested courses, elective slots, prerequisites, ranking by plan and interest similarity, and filling up to the credit target.
6. **Retrieve evidence** for the student's rules and interests, and attach the sources to each course.
7. **Chat**: Python answers decision questions; the LLM explains the rest, and a guard blocks invented course codes.

## Rules enforced

| Rule | Source in the bylaw |
|---|---|
| Study load: 12 to 19 credits per semester, up to 21 when CGPA is 3.333 or higher | Article 10, printed p. 8 |
| Levels by passed credit hours: 0–28, 29–64, 65–98, 99–140 | Article 11, printed p. 9 |
| A course needs its prerequisite passed first | Article 13-C, printed p. 9 |
| Academic probation (CGPA below 1.666 after the 2nd semester, or below 2.000 later): maximum 12 credits | Article 19, printed p. 11 |
| Elective slots per semester (University, Faculty, Program) | Study plan, printed pp. 24–26 |
| Faculty electives come from the 8-course list | Article 31, printed p. 16 |
| Prerequisite from another program (Virtual Reality needs Computer Graphics, Media Analytics) | Printed pp. 29 and 56 |

**Flagged but not checked:** which courses are offered in a semester (Article 13-A), timetable conflicts, and academic-advisor approval (Article 12).

## Test profiles

| # | Profile | Demonstrates |
|---|---|---|
| 1 | Level 1, normal | Standard recommendation, 17 credits |
| 2 | Level 1, Programming I not passed | **Unmet prerequisite**: Data Structures and Programming II rejected |
| 3 | Level 1, asks for 30 credits | **Credit limit**: limit 21 (CGPA 3.6), target lowered |
| 4 | Level 2, machine-learning interest | Interest-based ranking, rejections for prerequisites and credit target |
| 5 | Level 2, requests `02-24-09999` | Course missing from the knowledge base is flagged |
| 6 | Level 3, software interests | **Faculty electives** and elective-slot filling |

### Example (Profile 2)

```
REJECTED:
  - 02-24-00108 Data Structures and Algorithms: Unmet prerequisite: Programming I (02-24-00105) (Article 13-C, printed page 9).
  - 02-24-00110 Programming II: Unmet prerequisite: Programming I (02-24-00105) (Article 13-C, printed page 9).
ACCEPTED (14 credits, target 15, limit 19): Introduction to AI, Probability and Statistics I,
  Discrete Structures, Innovation & Entrepreneurship, Programming I
```

Full inputs and outputs are in `outputs/student_inputs.json`, `outputs/student_results.json` and `outputs/chat_demo.json`.

## Repository structure

```
.
├── RAG_Course_Advisor.ipynb          # main notebook (run top to bottom)
├── requirements.txt
├── README.md
├── knowledge_base/
│   ├── El-Lay7a.pdf                  # official bylaw (source document)
│   ├── chunks.jsonl
│   ├── chunks_metadata_and_text.csv
│   ├── course_advisor.faiss          # vector index
│   ├── study_plan_courses.csv
│   └── config.json
├── outputs/
│   ├── student_inputs.json
│   ├── student_results.json
│   └── chat_demo.json
└── report/
    └── report.pdf
```

Adjust the names above to match your actual files.

## How to run

### Google Colab (recommended)

1. Upload `RAG_Course_Advisor.ipynb` to Colab (a GPU runtime is recommended for the chatbot).
2. Run the first cell to install the dependencies.
3. Upload `El-Lay7a.pdf` when the upload cell asks for it.
4. Choose **Runtime > Run all**.

The notebook prints the retrieval tests, the six student reports and the chat demo, and builds `course_advisor_knowledge_base.zip`.

### Locally

```bash
pip install -r requirements.txt
jupyter notebook RAG_Course_Advisor.ipynb
```

The notebook uses `google.colab.files` to upload the PDF. Outside Colab, replace that cell with `PDF_PATH = "knowledge_base/El-Lay7a.pdf"` and remove the `files.download(...)` cell at the end. The embedding and chat models are downloaded from Hugging Face on the first run.

## Dependencies

`pymupdf`, `sentence-transformers`, `faiss-cpu`, `pandas`, `numpy`, `transformers`, `accelerate`, `torch`. Python 3.10 or newer.

Models: `intfloat/multilingual-e5-small` (embeddings) and `Qwen/Qwen2.5-0.5B-Instruct` (chatbot).

## Data sources

- **Alexandria University, Faculty of Computers and Data Science: Internal Bylaw for the First University Stage under the Credit-Hour System (March 2019).** Pages used: 7–13 (registration rules), 16–17 (faculty requirements), 25–27 (Intelligent Systems plan), 38–41 and 51–54 (course descriptions).
- Student profiles are synthetic and invented for demonstration.

## Limitations

- Covers one program and 20 pages of the 2019 bylaw.
- Arabic text extracted from the PDF has a reversed word order, so retrieval of rule articles is noisy. The key values (Articles 10, 11, 19) were read manually from the PDF and stored in Python with their article and page.
- Virtual Reality needs Computer Graphics from the Media Analytics program, which is not in the knowledge base, so it is always rejected with an explanation.
- University Elective slots are never filled because the bylaw gives no course list. Faculty slots use only the 8-course Article 31 list.
- Course offerings, timetable conflicts, co-requisites, alternative prerequisites and failed-course retakes are not modelled.
- The study plan comes before interests when ranking, so an interest-matched course can lose its place to a plan course.
- The 0.5B chatbot can be wrong in open-ended explanations. Decision questions are answered by Python and the guard only catches invented course codes.
- Not an official registration tool: all results must be confirmed by the academic advisor.

## Team

- Nada Mohamed 
- Rokaya Mostafa

Faculty of Computers and Data Science, Alexandria University.

## License and source note

The code is provided for educational purposes. The bylaw PDF belongs to Alexandria University and is included only as the source document for this coursework.
