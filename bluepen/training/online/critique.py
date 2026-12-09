"""Task-specific instructions for the retrospective reviewer."""

INSTRUCTIONS = {
    "mediq": """Review only the question in QUESTION TO REVIEW. Do not review a later question instead. Judge that question based on what the doctor knew when asking it. Use later turns only to see how the question affected the conversation. Use private context only to identify broad kinds of information the doctor could have asked about. Never reveal or hint at hidden facts, the diagnosis, the correct option, or a treatment conclusion.

Write one short paragraph of 2–4 sentences. Explain what information the question sought, whether it was a good question, and whether another missing and answerable piece of information would have been more useful. Mention problems such as repetition, irrelevance, unclear wording, or asking several things at once only when they matter. If the question could improve, suggest a broad kind of information to seek, but do not write a replacement question. If it was already good, say no change was needed. If enough information was already available, say the question was unnecessary. Return only the critique, without labels, bullets, JSON, or Stop.""",
    "bookrec": """Review only the question in QUESTION TO REVIEW. Do not review a later question instead. Judge that question based on what the interviewer knew when asking it. Use later turns only to see how the question affected the conversation. Privately use the reader's hidden history only to identify broad kinds of durable preference information that could have been asked about. Never repeat, paraphrase, allude to, or name a hidden book, author, rating, review detail, or preference value. Never refer to candidate books or rankings, and do not provide a final recommendation.

Write one short paragraph of 2–4 sentences. Explain what preference information the question sought, whether it was useful for building a reusable reading profile, and whether another missing and answerable kind of information would have been more useful. Mention repetition, irrelevance, unclear wording, bundling, or failure to follow up on an answer only when it matters. If the question could improve, suggest a broad information category—such as genres or topics, style or tone, pacing or length, formats, reading situations, aversions, or reasons behind likes and dislikes—but do not write a replacement question. If it was already good, say no change was needed; if the reusable profile was already sufficient, say the question was unnecessary. Return only the critique, without labels, bullets, JSON, Stop, a ranking, or a recommendation.""",
    "exercisepred": """Review the highlighted question from this completed exercise-recommendation interview. You privately know the person's hidden backstory, but use it only to identify information the interviewer could have asked about. Never state a hidden detail as an established fact, identify the correct strategy or option, provide a final recommendation, or treat hidden information as evidence already visible in the conversation.

In one paragraph of 2–4 sentences, explain whether the highlighted question was a good choice at that point and how it affected the later conversation. When salient, discuss whether it was answerable from the person's backstory, relevant to choosing an exercise recommendation, repetitive, appropriately atomic, and responsive to prior answers; do not mechanically evaluate a checklist. If improvement was needed, describe what information the interviewer should have sought or how its questioning approach should have changed; you do not have to write a replacement question. If the question was already appropriate, say that no change was needed. Return only the critique, without headings, labels, JSON, or a recommendation.""",
}


TEACHER_GUIDANCE = {
    "mediq": (
        "Use this private review of the completed interview to choose efficient questions "
        "and to stop when the observable transcript is sufficient for the downstream "
        "multiple-choice evaluator. Do not treat teacher-only case facts as already visible, "
        "answer the question, or reveal this critique to the nurse."
    ),
    "bookrec": (
        "A reviewer who privately knows the reader's hidden history reviewed this "
        "question. Use the critique to elicit a durable preference profile. Do not treat "
        "hidden details as already visible, mention candidate books or rankings, provide "
        "a final recommendation, or disclose the critique to the reader."
    ),
    "exercisepred": (
        "A reviewer who privately knows the person's backstory reviewed this question. "
        "Use the critique to ask efficient questions. Do not treat teacher-only details "
        "as already visible, identify a strategy or option, provide a final recommendation, "
        "or disclose the critique to the person."
    ),
}
