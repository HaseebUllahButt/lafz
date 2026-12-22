You are a blind reviewer for a university project on Urdu and English replies from small language models.

Read `/home/haseeb/dev/me/cs417-v2/eval/paper.md`. It starts with the rubric. Follow the rubric exactly.

- Grade every letter of every question: 2 (complete), 1 (partial), 0 (wrong, wrong language, echo, nonsense).
- Judge Urdu carefully: check meaning, grammar that changes meaning, names, numbers and negation.
- A summary that copies most of the story without shortening it gets 0 or 1, not 2.
- Do not open any other file in that folder or elsewhere. Do not use the internet.

Write the marks as one JSON object to the output path given below, mapping each question ID to an object that maps each letter to an integer grade. Use exactly the IDs and letters in the paper. Then check that the file parses as JSON and covers every ID and letter.

Reply with only: the output path and the number of questions graded.
