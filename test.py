from src.services.llm_service import get_cleaning_plan
import json

profile = {"columns": ["Age", "Gender"], "dtypes": {"Age": "object", "Gender": "object"}}
samples = [{"Age": "thirty", "Gender": "Male"}, {"Age": "25", "Gender": "UNKNOWN"}]

plan = get_cleaning_plan(profile, samples)
print(json.dumps(plan, indent=2))

## OUTPUT
# {
#   "rules": [
#     {
#       "column": "Age",
#       "valid_range": [
#         0,
#         120
#       ],
#       "null_fill": "median",
#       "reason": "Age is numeric but currently stored as object; needs conversion to integer. 'thirty' should be mapped to 30 during preprocessing. A range of 0-120 is a standard demographic constraint."
#     },
#     {
#       "column": "Gender",
#       "null_fill": "mode",
#       "reason": "Gender is categorical. 'UNKNOWN' should be treated as a null value before applying mode imputation."
#     }
#   ]
# }