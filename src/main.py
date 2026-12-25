from src.graph.builder import graph
from pathlib import Path
from dotenv import load_dotenv
from src.evaluation.trajectory_evals import evaluate_trajectory

load_dotenv()



# result = graph.invoke({"file_path": "data/messy_employee_data.csv"})

result = graph.invoke(
    {"file_path": "data/messy_employee_data.csv"},
    config={
        "configurable": {"thread_id": "test-003"},
        "tags": ["production", "csv-analysis", "v1.01"],
        "metadata": {
            "user_id": "dev",
            "session_id": "test-003",
            "csv_filename": "messy_employee_data.csv",
        },
    },
)
eval_result = evaluate_trajectory(graph, "test-003")
print("Trajectory eval:", eval_result)
print("quality_score:", result.get("quality_score"))
print("quality_reason:", result.get("quality_reason"))
print("Strict match:", eval_result["strict_match"]["score"])
print("LLM judge:", eval_result["llm_judge"]["score"])
# print(result["cleaning_log"])
# print(result["cleaned_df"].dtypes)
# print("ANALYSIS:\n", result.get("analysis"))
# print("\nREPORT PATH EXISTS:", Path("data/messy_employee_data_cleaned.md").exists())
# print("\nCLEANED PATH:", result.get("cleaned_path"))