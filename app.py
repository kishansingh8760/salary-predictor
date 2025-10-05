import gradio as gr
import joblib

# Load model
model = joblib.load("salary_predictor.pkl")

# Prediction function
def predict_salary(cgpa, tier, internships, projects):
    data = [[cgpa, tier, internships, projects]]
    prediction = model.predict(data)[0]
    return f"₹ {int(prediction):,}"

# Gradio UI
demo = gr.Interface(
    fn=predict_salary,
    inputs=[
        gr.Number(label="CGPA"),
        gr.Radio([1, 2, 3], label="College Tier"),
        gr.Number(label="Internships Done"),
        gr.Number(label="Projects Done")
    ],
    outputs="text",
    title="💼 Salary Predictor",
    description="Enter your details and predict your expected salary!"
)

demo.launch()
