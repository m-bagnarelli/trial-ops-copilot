# RAG retrieval eval

Embeddings: `BAAI/bge-small-en-v1.5` · questions: 15 · k = 5

| Mode | hit@1 | hit@5 | recall@5 | MRR |
| --- | --- | --- | --- | --- |
| dense | 0.8 | 1.0 | 0.933 | 0.889 |
| bm25 | 0.733 | 0.8 | 0.767 | 0.756 |
| hybrid | 0.733 | 0.933 | 0.9 | 0.786 |

## Dense (default mode), per question

| Question | Expected | hit@5 | Top 1 |
| --- | --- | --- | --- |
| How often should those sites be visited according to our SOP and ICH E6? | SOP-MON-001 §3, ICH E6(R3) §3.11.4 | ✅ | SOP-MON-001 §3 Visit frequency |
| How often are interim monitoring visits done while a site is enrolling? | SOP-MON-001 §3 | ✅ | SOP-MON-001 §3 Visit frequency |
| When is a site considered overdue for a monitoring visit? | SOP-MON-001 §3, SOP-MON-001 §4 | ✅ | SOP-MON-001 §4 Overdue sites |
| Who visits the site if the primary CRA is not available? | SOP-MON-001 §4, SOP-ACT-003 §2 | ✅ | SOP-ACT-003 §2 CRA assignment |
| Can a CRA from another country be assigned to monitor a site? | SOP-ACT-003 §2, SOP-MON-001 §5 | ✅ | SOP-ACT-003 §2 CRA assignment |
| How are protocol deviations classified by severity? | SOP-DEV-002 §3 | ✅ | SOP-DEV-002 §2 Definitions |
| How quickly must a critical deviation be recorded and reported to the CTM? | SOP-DEV-002 §4 | ✅ | SOP-DEV-002 §4 Recording |
| When does an issue go to the Project Director? | SOP-ESC-004 §2 | ✅ | ICH E6(R3) §4.3.7 Technical Support |
| When is the monitoring visit report due and who approves it? | SOP-MON-001 §7, ICH E6(R3) §3.11.4 | ✅ | SOP-MON-001 §7 Visit report |
| What is the aim of trial monitoring and can it be done remotely or centrally? | ICH E6(R3) §3.11.4 | ✅ | ICH E6(R3) §3.11.4 Monitoring |
| What should the sponsor do when an investigator does not comply with the protocol? | ICH E6(R3) §3.12 | ✅ | ICH E6(R3) §2.5 Compliance with Protocol |
| What must happen before a participant takes part in the trial regarding informed consent? | ICH E6(R3) §2.8 | ✅ | ICH E6(R3) §2.8 Informed Consent of Trial Participants |
| What is the definition of an adverse event? | ICH E6(R3) Glossary | ✅ | ICH E6(R3) Glossary |
| How long should the sponsor keep the essential records of a trial? | ICH E6(R3) §3.16.3, ICH E6(R3) §C.2 | ✅ | ICH E6(R3) §3.16.3 Record Keeping and Retention |
| How should the sponsor identify and control risks to critical-to-quality factors? | ICH E6(R3) §3.10.1, ICH E6(R3) §3.10 | ✅ | ICH E6(R3) §3.10.1 Risk Management |
