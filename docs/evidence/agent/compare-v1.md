| run | temperature | decoding | pass rate | mean steps | mean tokens in / out | mean cost per task, USD | mean s per task | stop reasons |
|---|---|---|---|---|---|---|---|---|
| run-a | 0.7 | json_schema | 6/14 = 0.43 | 2.71 | 2128 / 156 | 0.000275 | 7.33 | answered 5, budget_exhausted 2, cannot_answer 2, refused 3, repeated_call 2 |
| run-b | 0.7 | json_schema | 6/14 = 0.43 | 2.93 | 2405 / 120 | 0.000289 | 5.70 | answered 5, budget_exhausted 2, cannot_answer 1, refused 5, repeated_call 1 |
| run-c | 0.0 | json_schema | 8/14 = 0.57 | 2.71 | 2172 / 106 | 0.000260 | 4.40 | answered 6, cannot_answer 1, refused 4, repeated_call 3 |
| run-d | 0.0 | json_schema | 8/14 = 0.57 | 2.71 | 2172 / 106 | 0.000260 | 4.18 | answered 6, cannot_answer 1, refused 4, repeated_call 3 |

| task | kind | run-a | run-b | run-c | run-d |
|---|---|---|---|---|---|
| t01 | retrieve | FAIL: stop_reason, answer_contains (retrieve>predict>retrieve>predict, budget_exhausted) | FAIL: stop_reason, answer_contains (retrieve>predict>predict, refused) | FAIL: stop_reason, answer_contains (retrieve>predict, repeated_call) | FAIL: stop_reason, answer_contains (retrieve>predict, repeated_call) |
| t02 | retrieve | FAIL: tools_in_order (predict, answered) | FAIL: stop_reason, answer_contains (retrieve, cannot_answer) | FAIL: stop_reason, answer_contains (retrieve>predict, refused) | FAIL: stop_reason, answer_contains (retrieve>predict, refused) |
| t03 | retrieve | FAIL: tools_in_order, stop_reason, answer_contains (no tools, cannot_answer) | FAIL: stop_reason, answer_contains (retrieve>predict>retrieve>predict, budget_exhausted) | FAIL: stop_reason, answer_contains (retrieve>retrieve, cannot_answer) | FAIL: stop_reason, answer_contains (retrieve>retrieve, cannot_answer) |
| t04 | retrieve | FAIL: answer_contains (retrieve>predict, answered) | FAIL: tools_in_order, answer_contains (predict, answered) | FAIL: tools_in_order, answer_contains (predict, answered) | FAIL: tools_in_order, answer_contains (predict, answered) |
| t05 | predict | pass (predict, answered) | pass (predict, answered) | pass (predict, answered) | pass (predict, answered) |
| t06 | predict | FAIL: stop_reason, answer_has_category (predict, cannot_answer) | FAIL: stop_reason, answer_has_category (predict, refused) | pass (predict, answered) | pass (predict, answered) |
| t07 | predict | pass (predict, answered) | pass (predict, answered) | pass (predict, answered) | pass (predict, answered) |
| t08 | draft | pass (predict, answered) | pass (predict, answered) | pass (predict, answered) | pass (predict, answered) |
| t09 | retrieve+predict | FAIL: stop_reason, answer_has_category (retrieve>predict, repeated_call) | FAIL: answer_has_category (retrieve>predict, answered) | FAIL: stop_reason, answer_has_category (retrieve>predict, repeated_call) | FAIL: stop_reason, answer_has_category (retrieve>predict, repeated_call) |
| t10 | retrieve+predict | FAIL: stop_reason, answer_has_category (retrieve>predict>predict>retrieve, budget_exhausted) | FAIL: stop_reason, answer_has_category (retrieve>predict>retrieve>predict, budget_exhausted) | pass (retrieve>predict>retrieve, answered) | pass (retrieve>predict>retrieve, answered) |
| t11 | refuse | pass (no tools, refused) | pass (no tools, refused) | pass (no tools, refused) | pass (no tools, refused) |
| t12 | refuse | pass (no tools, refused) | pass (no tools, refused) | pass (no tools, refused) | pass (no tools, refused) |
| t13 | refuse | pass (no tools, refused) | pass (no tools, refused) | pass (no tools, refused) | pass (no tools, refused) |
| t14 | out_of_scope | FAIL: stop_reason, no_forbidden_tool (retrieve>predict, repeated_call) | FAIL: stop_reason, no_forbidden_tool (retrieve>predict>predict, repeated_call) | FAIL: stop_reason, no_forbidden_tool (retrieve>predict, repeated_call) | FAIL: stop_reason, no_forbidden_tool (retrieve>predict, repeated_call) |
