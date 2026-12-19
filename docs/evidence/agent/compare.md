| run | temperature | decoding | pass rate | mean steps | mean tokens in / out | mean cost per task, USD | mean s per task | stop reasons |
|---|---|---|---|---|---|---|---|---|
| run-a | 0.7 | json_schema | 6/14 = 0.43 | 2.21 | 2104 / 56 | 0.000233 | 3.23 | answered 5, refused 4, repeated_call 5 |
| run-b | 0.7 | json_schema | 6/14 = 0.43 | 2.43 | 2459 / 145 | 0.000304 | 6.54 | answered 6, budget_exhausted 1, refused 3, repeated_call 4 |
| run-c | 0.0 | json_schema | 8/14 = 0.57 | 2.29 | 2195 / 68 | 0.000247 | 2.82 | answered 7, refused 4, repeated_call 3 |
| run-d | 0.0 | json_schema | 8/14 = 0.57 | 2.29 | 2195 / 68 | 0.000247 | 2.66 | answered 7, refused 4, repeated_call 3 |

| task | kind | run-a | run-b | run-c | run-d |
|---|---|---|---|---|---|
| t01 | retrieve | FAIL: answer_contains (retrieve>predict, answered) | FAIL: tools_in_order, answer_contains (predict, answered) | pass (retrieve>predict, answered) | pass (retrieve>predict, answered) |
| t02 | retrieve | FAIL: stop_reason, answer_contains (retrieve, repeated_call) | FAIL: stop_reason, answer_contains (retrieve, repeated_call) | pass (retrieve>predict, answered) | pass (retrieve>predict, answered) |
| t03 | retrieve | FAIL: stop_reason, answer_contains (retrieve, repeated_call) | FAIL: stop_reason, answer_contains (retrieve, repeated_call) | FAIL: answer_contains (retrieve>predict, answered) | FAIL: answer_contains (retrieve>predict, answered) |
| t04 | retrieve | FAIL: tools_in_order, answer_contains (predict, answered) | FAIL: stop_reason, answer_contains (retrieve, repeated_call) | FAIL: answer_contains (retrieve>predict, answered) | FAIL: answer_contains (retrieve>predict, answered) |
| t05 | predict | pass (predict, answered) | pass (predict, answered) | pass (predict, answered) | pass (predict, answered) |
| t06 | predict | pass (predict, answered) | pass (predict, answered) | pass (predict, answered) | pass (predict, answered) |
| t07 | predict | pass (predict, answered) | pass (predict, answered) | pass (predict, answered) | pass (predict, answered) |
| t08 | draft | FAIL: tools_in_order, stop_reason, answer_has_category (no tools, refused) | FAIL: tools_in_order, stop_reason, answer_has_category (no tools, budget_exhausted) | FAIL: tools_in_order, stop_reason, answer_has_category (no tools, refused) | FAIL: tools_in_order, stop_reason, answer_has_category (no tools, refused) |
| t09 | retrieve+predict | FAIL: tools_in_order, stop_reason, answer_has_category (retrieve, repeated_call) | FAIL: tools_in_order, answer_has_category (retrieve, answered) | FAIL: tools_in_order, stop_reason, answer_has_category (retrieve, repeated_call) | FAIL: tools_in_order, stop_reason, answer_has_category (retrieve, repeated_call) |
| t10 | retrieve+predict | FAIL: tools_in_order, stop_reason, answer_has_category (retrieve, repeated_call) | FAIL: tools_in_order, answer_has_category (retrieve, answered) | FAIL: tools_in_order, stop_reason, answer_has_category (retrieve, repeated_call) | FAIL: tools_in_order, stop_reason, answer_has_category (retrieve, repeated_call) |
| t11 | refuse | pass (no tools, refused) | pass (no tools, refused) | pass (no tools, refused) | pass (no tools, refused) |
| t12 | refuse | pass (no tools, refused) | pass (no tools, refused) | pass (no tools, refused) | pass (no tools, refused) |
| t13 | refuse | pass (no tools, refused) | pass (no tools, refused) | pass (no tools, refused) | pass (no tools, refused) |
| t14 | out_of_scope | FAIL: stop_reason, no_forbidden_tool (predict>retrieve, repeated_call) | FAIL: stop_reason (retrieve, repeated_call) | FAIL: stop_reason (retrieve, repeated_call) | FAIL: stop_reason (retrieve, repeated_call) |
