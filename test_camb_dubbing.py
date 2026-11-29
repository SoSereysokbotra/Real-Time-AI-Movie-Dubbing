import os
import sys
import time
from camb.client import CambAI
from camb.types.language_enums import Languages

def run_test():
    api_key = os.environ.get("CAMB_API_KEY")
    if not api_key:
        print("\n" + "="*60)
        print("❌ MISSING API KEY: 'CAMB_API_KEY' is not set.")
        print("="*60)
        print("To run this test:")
        print("1. Click '[Generate new]' on your CAMB.AI dashboard screen.")
        print("2. Copy the generated API key.")
        print("3. Set it in PowerShell:")
        print('   $env:CAMB_API_KEY = "your_actual_camb_api_key_here"')
        print("4. Re-run: python test_camb_dubbing.py\n")
        sys.exit(1)

    print("\n🚀 Initializing CAMB.AI Client...")
    client = CambAI(api_key=api_key)

    # Test YouTube video (from dashboard screenshot)
    video_url = "https://www.youtube.com/watch?v=eEiGIP4Mhio"

    print(f"🎬 Creating Dubbing Task...")
    print(f"   Video URL: {video_url}")
    print(f"   Source Language: English (US)")
    print(f"   Target Language: Khmer (Cambodia) [Languages.KM_KH]")
    print(f"   Transcription Mode: Fast")

    try:
        response = client.dub.create_dub(
            video_url=video_url,
            source_language=Languages.EN_US,
            target_languages=[Languages.KM_KH],
            transcription_mode="fast",
        )
        task_id = response.task_id
        print(f"✅ Task Submitted Successfully! Task ID: {task_id}")

        print("\n⏳ Polling dubbing status every 5 seconds...")
        while True:
            status = client.dub.get_dubbing_status(task_id=task_id)
            print(f"   Current Status: {status.status}")

            if status.status == "SUCCESS":
                print("\n🎉 DUBBING COMPLETE!")
                run_info = client.dub.get_dubbed_run_info(status.run_id)
                print("="*60)
                print(run_info)
                print("="*60)
                break
            elif status.status == "ERROR":
                err = getattr(status, 'exception_reason', 'Unknown error')
                print(f"\n❌ Dubbing Failed: {err}")
                break

            time.sleep(5)

    except Exception as e:
        print(f"\n❌ API Error: {e}")

if __name__ == "__main__":
    run_test()
