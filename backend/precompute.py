"""Analyze every bundled sample once so the gallery opens instantly.

Run at image build time:  python precompute.py
"""
import main

for slug in main.ATTRIBUTION:
    result = main.sample_analysis(slug)
    main.sample_thumb(slug)
    q = result["queen"]
    print(f"{slug:24s} bees {result['bees']['total_estimate']:4d}  queen {'yes' if q['present'] else 'no '}  "
          f"food {result['comb']['food_share']:.0%}  brood {result['comb']['brood_share']:.0%}  {result['seconds']}s",
          flush=True)
