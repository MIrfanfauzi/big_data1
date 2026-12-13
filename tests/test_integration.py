# -*- coding: utf-8 -*-
"""
Unit & Integration Tests for:
- Interactive analytics local CSV loader & province coordinates
- Geo mapper enrichment & province aggregation
- Analytics engine KPIs & LR vs NB deltas
- Insights content structure
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


class TestIntegrationSuite(unittest.TestCase):
    def test_interactive_analytics_csv_loader_and_province_coords(self):
        from services.interactive_analytics import PROVINCE_COORDS, load_analytics_views

        data = load_analytics_views()
        for view_name, df in data["views"].items():
            self.assertFalse(df.empty, f"Expected non-empty DataFrame for {view_name}")

        df_prov = data["df_province"]
        self.assertFalse(df_prov.empty, "Expected non-empty province DataFrame")
        self.assertTrue({"province", "predicted_category", "total_jobs", "lat", "lon"}.issubset(df_prov.columns))
        for prov in df_prov["province"].unique():
            self.assertIn(prov, PROVINCE_COORDS)

    def test_geo_mapper_enrich_and_aggregate(self):
        import pandas as pd
        from services.geo_mapper import (
            FALLBACK_LABEL,
            aggregate_geo_summary,
            enrich_locations,
        )

        df_sample = pd.DataFrame(
            {
                "location": [
                    "Jakarta Selatan",
                    "Bandung, Jawa Barat",
                    "Surabaya",
                    "Kuta, Bali",
                    "Remote / Indonesia",
                    None,
                ],
                "predicted_category": [
                    "IT & Engineering",
                    "Marketing",
                    "Manufacturing",
                    "Hospitality & F&B",
                    "Other",
                    "Other",
                ],
                "is_correct": [True, True, False, True, False, True],
                "salary_max": [15000000.0, 9000000.0, 8000000.0, 7000000.0, 6000000.0, None],
            }
        )

        enriched = enrich_locations(df_sample)
        self.assertTrue({"province", "city_clean", "lat", "lon"}.issubset(enriched.columns))
        self.assertEqual(
            enriched["province"].tolist(),
            ["Jakarta Raya", "Jawa Barat", "Jawa Timur", "Bali", FALLBACK_LABEL, FALLBACK_LABEL],
        )
        self.assertTrue(((enriched["lat"] >= -11.0) & (enriched["lat"] <= 6.0)).all())
        self.assertTrue(((enriched["lon"] >= 95.0) & (enriched["lon"] <= 141.0)).all())

        summary = aggregate_geo_summary(enriched, include_unknown=False)
        self.assertEqual(len(summary), 4)
        self.assertNotIn(FALLBACK_LABEL, summary["province"].tolist())
        self.assertEqual(
            list(summary.columns),
            ["province", "lat", "lon", "total_jobs", "top_category", "accuracy_pct", "avg_salary_max"],
        )

        summary_with_unknown = aggregate_geo_summary(enriched, include_unknown=True)
        self.assertIn(FALLBACK_LABEL, summary_with_unknown["province"].tolist())
        self.assertEqual(int(summary_with_unknown["total_jobs"].sum()), 6)

    def test_analytics_engine_kpis_lr_vs_nb_deltas(self):
        from services.analytics_engine import (
            BASELINE_TOP1_ACC,
            compute_confusion_and_pairs,
            compute_dashboard_kpis,
            generate_fallback_data,
        )

        df_preds, df_metrics, _ = generate_fallback_data()
        lr_kpis = compute_dashboard_kpis(
            df_preds, df_metrics, "Logistic Regression (L2 Normalized)"
        )
        nb_kpis = compute_dashboard_kpis(
            df_preds, df_metrics, "Multinomial Naive Bayes"
        )

        self.assertAlmostEqual(lr_kpis["baseline_acc"], BASELINE_TOP1_ACC, places=4)
        self.assertAlmostEqual(lr_kpis["top1_acc"], 0.7916, places=4)
        self.assertAlmostEqual(lr_kpis["top1_delta"], 0.0884, places=4)
        self.assertAlmostEqual(nb_kpis["top1_acc"], 0.7539, places=4)
        self.assertAlmostEqual(nb_kpis["top1_delta"], 0.0507, places=4)
        self.assertNotAlmostEqual(lr_kpis["top1_delta"], nb_kpis["top1_delta"], places=4)
        self.assertEqual(lr_kpis["filtered_count"], len(df_preds))
        self.assertGreater(lr_kpis["filtered_acc"], 0.0)

        cm, pairs = compute_confusion_and_pairs(df_preds, top_n=5)
        self.assertFalse(cm.empty)
        self.assertLessEqual(len(pairs), 5)
        self.assertTrue({"category_label", "predicted_category", "Jumlah", "Pasangan"}.issubset(pairs.columns))

    def test_insights_content_structure(self):
        from services.insights_content import (
            ANALYTICAL_CONCLUSIONS,
            BASELINE_ACCURACY,
            MAP_AND_TABLEAU_GUIDE,
            PROJECT_GOAL,
            TOP1_VS_TOP2_EXPLANATION,
            get_analytical_summary,
        )

        self.assertAlmostEqual(BASELINE_ACCURACY, 0.7032, places=4)
        self.assertIn("title", PROJECT_GOAL)
        self.assertIn("summary", PROJECT_GOAL)
        self.assertGreaterEqual(len(PROJECT_GOAL["highlights"]), 3)

        self.assertIn("metrics", TOP1_VS_TOP2_EXPLANATION)
        self.assertEqual(len(TOP1_VS_TOP2_EXPLANATION["metrics"]), 2)

        self.assertEqual(len(ANALYTICAL_CONCLUSIONS), 4)
        for item in ANALYTICAL_CONCLUSIONS:
            self.assertTrue({"id", "title", "metric", "summary", "implication"}.issubset(item.keys()))

        self.assertIn("streamlit_map", MAP_AND_TABLEAU_GUIDE)
        self.assertIn("tableau_desktop", MAP_AND_TABLEAU_GUIDE)

        summary = get_analytical_summary()
        self.assertEqual(summary["baseline_accuracy"], BASELINE_ACCURACY)


if __name__ == "__main__":
    unittest.main()
