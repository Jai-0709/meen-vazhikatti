"""
scheduler.py — APScheduler job that runs daily at 4:00 AM IST.

Workflow:
  1. Fetch today's satellite data for all 5 districts
  2. Run ML prediction for each district
  3. Get all active fishermen from the database
  4. Send WhatsApp prediction alert to each fisherman
  5. Log results to alerts_log table
  6. Print summary
"""

import os
import sys
from datetime import datetime
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.database import SessionLocal, AlertLog, Fisherman
from backend.services.satellite import get_all_ocean_data
from backend.services.predictor import predict_for_district
from backend.services.whatsapp import send_prediction_alert


def daily_prediction_job():
    """
    The main scheduled job — runs at 4 AM IST every day.
    Fetches data, predicts zones, and sends WhatsApp alerts.
    """
    print(f"\n⏰ [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Running daily prediction job...")

    # Step 1: Fetch satellite data
    print("  Step 1: Fetching satellite data...")
    all_ocean_data = get_all_ocean_data()

    # Step 2: Run predictions
    print("  Step 2: Running ML predictions...")
    all_predictions = {}
    for data in all_ocean_data:
        district = data["district"]
        zones = predict_for_district(district, data)
        all_predictions[district] = {"zones": zones, "ocean_data": data}

    # Step 3: Get active fishermen
    print("  Step 3: Getting active fishermen...")
    db = SessionLocal()
    try:
        fishermen = db.query(Fisherman).filter(Fisherman.active == True).all()
        print(f"    Found {len(fishermen)} active fishermen")

        sent = 0
        failed = 0

        # Step 4: Send alerts
        print("  Step 4: Sending WhatsApp alerts...")
        for f in fishermen:
            district = f.district
            if district not in all_predictions:
                continue

            pred = all_predictions[district]
            result = send_prediction_alert(
                name=f.name,
                phone=f.phone,
                district=district,
                zones=pred["zones"],
                ocean_data=pred["ocean_data"],
            )

            # Step 5: Log to DB
            status = result.get("status", "failed")
            log = AlertLog(
                fisherman_id=f.id,
                message=f"Prediction alert for {district}",
                status=status,
                sent_at=datetime.utcnow(),
            )
            db.add(log)

            if status in ("sent", "demo"):
                sent += 1
            else:
                failed += 1

        db.commit()

        # Step 6: Summary
        total = sent + failed
        print(f"\n  📊 Summary: Sent {sent} / {total} alerts successfully")
        if failed:
            print(f"  ⚠ {failed} alerts failed")

    except Exception as e:
        print(f"  ❌ Scheduler error: {e}")
        db.rollback()
    finally:
        db.close()


def start_scheduler():
    """
    Start the APScheduler with a daily job at 4:00 AM IST.
    IST is UTC+5:30, so 4:00 AM IST = 22:30 UTC (previous day).
    """
    scheduler = BackgroundScheduler(timezone="Asia/Kolkata")

    scheduler.add_job(
        daily_prediction_job,
        trigger=CronTrigger(hour=4, minute=0, timezone="Asia/Kolkata"),
        id="daily_prediction",
        name="Daily Fish Zone Prediction & Alerts",
        replace_existing=True,
    )

    scheduler.start()
    print("⏰ Scheduler started — daily prediction job at 4:00 AM IST")
    return scheduler
