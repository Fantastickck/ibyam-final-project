"""Локальные проверки инструментов без вызовов модели."""

import unittest

from final_project.tools import (
    build_study_plan,
    calculate_hours,
    get_course,
)


class ToolsTests(unittest.TestCase):
    def test_hours(self):
        result = calculate_hours.invoke({"weeks": 4, "hours_per_week": 6})
        self.assertEqual(result["total_hours"], 24)

    def test_invalid_load(self):
        result = calculate_hours.invoke({"weeks": -1, "hours_per_week": 6})
        self.assertIn("error", result)

    def test_unknown_course(self):
        result = get_course.invoke({"course_id": "unknown"})
        self.assertIn("error", result)

    def test_plan(self):
        result = build_study_plan.invoke(
            {"course_id": "rag", "days_per_week": 3}
        )
        self.assertEqual(len(result["plan"]), 5)
        self.assertEqual(result["minutes_per_day"], 80)
        invalid = build_study_plan.invoke(
            {"course_id": "rag", "days_per_week": 0}
        )
        self.assertIn("error", invalid)


if __name__ == "__main__":
    unittest.main()
