async function request(path, options = {}) {
  const res = await fetch(`/api${path}`, options);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* not JSON */
    }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.status === 204 ? null : res.json();
}

const json = (method, body) => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request("/health"),
  courses: () => request("/courses"),
  upload: (file, title) => {
    const form = new FormData();
    form.append("file", file);
    if (title) form.append("title", title);
    return request("/courses", { method: "POST", body: form });
  },
  chat: (course_id, student_id, message) => request("/tutor/chat", json("POST", { course_id, student_id, message })),
  history: (course_id, student_id) =>
    request(`/tutor/history?course_id=${encodeURIComponent(course_id)}&student_id=${encodeURIComponent(student_id)}`),
  resetHistory: (course_id, student_id) =>
    request(`/tutor/history?course_id=${encodeURIComponent(course_id)}&student_id=${encodeURIComponent(student_id)}`, {
      method: "DELETE",
    }),
  quiz: (course_id, level, n, topic) => request("/quiz/generate", json("POST", { course_id, level, n, topic })),
  grade: (course_id, question, answer) => request("/quiz/grade", json("POST", { course_id, question, answer })),
};
