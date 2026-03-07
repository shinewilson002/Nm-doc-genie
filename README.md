step 1:

!pip install -U transformers

step 2:

from transformers import pipeline

pipe = pipeline("text-generation", model="ibm-granite/granite-3.3-2b-instruct")
messages = [
    {"role":"user","content":"who are you"},
]
pipe(messages)

step 3:



from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.3-2b-instruct")
model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3.3-2b-instruct")

messages = [
    {"role": "user", "content": "Who are you?"},
]

inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=40)

print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:]))


step 4:



!pip install -q gradio transformers torch black autopep8 reportlab requests


step 5:



import ast
import gradio as gr
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Preformatted
from reportlab.lib.styles import getSampleStyleSheet
from datetime import datetime


# ----------------------------
# Core Analyzer Class
# ----------------------------
class DocGenieAnalyzer:

    @staticmethod
    def extract_function_signature(code):
        tree = ast.parse(code)
        functions = []

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):

                params = []

                for arg in node.args.args:
                    param_type = None
                    if arg.annotation:
                        param_type = ast.unparse(arg.annotation)

                    params.append({
                        "name": arg.arg,
                        "type": param_type,
                        "default": None
                    })

                # Handle default values
                defaults = node.args.defaults
                for i in range(len(defaults)):
                    params[len(params) - len(defaults) + i]["default"] = ast.unparse(defaults[i])

                # Return type
                return_type = None
                if node.returns:
                    return_type = ast.unparse(node.returns)

                functions.append({
                    "name": node.name,
                    "params": params,
                    "return_type": return_type,
                    "node": node
                })

        return functions

    @staticmethod
    def analyze_function_logic(func_node):

        analysis = {
            "has_loops": False,
            "has_conditions": False,
            "operations": set(),
            "function_calls": set(),
            "returns": False
        }

        for node in ast.walk(func_node):

            if isinstance(node, (ast.For, ast.While)):
                analysis["has_loops"] = True

            if isinstance(node, ast.If):
                analysis["has_conditions"] = True

            if isinstance(node, ast.BinOp):
                if isinstance(node.op, ast.Add):
                    analysis["operations"].add("addition")
                if isinstance(node.op, ast.Sub):
                    analysis["operations"].add("subtraction")
                if isinstance(node.op, ast.Mult):
                    analysis["operations"].add("multiplication")
                if isinstance(node.op, ast.Div):
                    analysis["operations"].add("division")

            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    analysis["function_calls"].add(node.func.id)

            if isinstance(node, ast.Return):
                analysis["returns"] = True

        desc = "Performs computation"

        if analysis["has_conditions"]:
            desc += " with conditional logic"

        if analysis["has_loops"]:
            desc += " using loops"

        if analysis["function_calls"]:
            desc += " and calls helper functions"

        analysis["description"] = desc

        analysis["operations"] = list(analysis["operations"])
        analysis["function_calls"] = list(analysis["function_calls"])

        return analysis

    @staticmethod
    def generate_google_docstring(signature, analysis):

        lines = []

        summary = f"{signature['name']} function."
        lines.append(f'"""{summary}')
        lines.append("")
        lines.append(analysis["description"] + ".")
        lines.append("")

        if signature["params"]:
            lines.append("Args:")

            for p in signature["params"]:
                ptype = p["type"] if p["type"] else "Any"
                lines.append(f" {p['name']} ({ptype}): Description.")

            lines.append("")

        if signature["return_type"]:
            rtype = signature["return_type"]
        else:
            rtype = "Any"

        lines.append("Returns:")
        lines.append(f" {rtype}: Result of computation.")
        lines.append('"""')

        return "\n".join(lines)

    @staticmethod
    def generate_numpy_docstring(signature, analysis):

        lines = []

        summary = f"{signature['name']} function."
        lines.append(f'"""{summary}')
        lines.append("")
        lines.append(analysis["description"] + ".")
        lines.append("")

        if signature["params"]:
            lines.append("Parameters")
            lines.append("----------")

            for p in signature["params"]:
                ptype = p["type"] if p["type"] else "Any"
                lines.append(f"{p['name']} : {ptype}")
                lines.append(" Description.")

            lines.append("")

        lines.append("Returns")
        lines.append("-------")

        rtype = signature["return_type"] if signature["return_type"] else "Any"

        lines.append(rtype)
        lines.append(" Result of computation.")
        lines.append('"""')

        return "\n".join(lines)


# ----------------------------
# Export System
# ----------------------------
def export_pdf(content):

    filename = "docgenie_report.pdf"

    doc = SimpleDocTemplate(filename, pagesize=letter)
    styles = getSampleStyleSheet()

    story = []

    story.append(Paragraph("Doc-Genie Documentation Report", styles["Title"]))
    story.append(Spacer(1, 20))

    story.append(Paragraph(f"Generated: {datetime.now()}", styles["Normal"]))
    story.append(Spacer(1, 20))

    story.append(Preformatted(content, styles["Code"]))

    doc.build(story)

    return filename


def export_txt(content):

    filename = "docgenie_report.txt"

    with open(filename, "w", encoding="utf-8") as f:
        f.write("Doc-Genie Report\n")
        f.write(f"Generated: {datetime.now()}\n\n")
        f.write(content)

    return filename


# ----------------------------
# Main Generator
# ----------------------------
def generate_docstring(code, style):

    analyzer = DocGenieAnalyzer()

    functions = analyzer.extract_function_signature(code)

    if not functions:
        return "❌ No function found."

    output = ""

    for func in functions:

        analysis = analyzer.analyze_function_logic(func["node"])

        if style == "google":
            doc = analyzer.generate_google_docstring(func, analysis)
        else:
            doc = analyzer.generate_numpy_docstring(func, analysis)

        output += f"Function: {func['name']}\n"
        output += doc
        output += "\n\n"

    return output


# ----------------------------
# Gradio Interface
# ----------------------------
def build_ui():

    with gr.Blocks(title="Doc-Genie") as app:

        gr.Markdown("# 📄 Doc-Genie - Python Docstring Generator")

        with gr.Row():

            with gr.Column():

                code_input = gr.Code(
                    label="Python Code",
                    language="python",
                    value="""def calculate(x: int, y: float = 3.5) -> float:
    if x > 0:
        return x * y
    return y
"""
                )

                style = gr.Radio(
                    ["google", "numpy"],
                    label="Docstring Style",
                    value="google"
                )

                generate_btn = gr.Button("Generate Docstring")

            with gr.Column():

                output_box = gr.Textbox(
                    label="Generated Documentation",
                    lines=20
                )

                pdf_btn = gr.Button("Download PDF")
                txt_btn = gr.Button("Download TXT")

                pdf_file = gr.File()
                txt_file = gr.File()

        # Events
        generate_btn.click(
            generate_docstring,
            inputs=[code_input, style],
            outputs=output_box
        )

        pdf_btn.click(
            export_pdf,
            inputs=output_box,
            outputs=pdf_file
        )

        txt_btn.click(
            export_txt,
            inputs=output_box,
            outputs=txt_file
        )

    return app


# ----------------------------
# Run App
# ----------------------------
if __name__ == "__main__":

    app = build_ui()
    app.launch()


