from locust import HttpUser, task, between
import time
import os
import random
import json

class VideoUser(HttpUser):
    wait_time = between(2, 5)  # Increased wait time to reduce server load

    def on_start(self):
        """Upload a video once and create a session"""
        self.session_id = None
        self.ready_for_download = False
        self.processing_complete = False
        self.video_uploaded = False
        self.upload_attempts = 0
        self.max_upload_attempts = 3
        
        # Try to upload video with retries
        self.upload_video()

    def upload_video(self):
        """Upload video with error handling and retries"""
        video_path = "test_vid.mp4"
        
        if not os.path.exists(video_path):
            print(f"[ERROR] Video file {video_path} not found!")
            return
        
        self.upload_attempts += 1
        
        try:
            with open(video_path, "rb") as f:
                files = {"file": (video_path, f, "video/mp4")}
                
                with self.client.post("/process-defect-video/", files=files, 
                                    catch_response=True, timeout=30) as resp:
                    if resp.status_code == 200:
                        data = resp.json()
                        if "session_id" in data:
                            self.session_id = data.get("session_id")
                            self.video_uploaded = True
                            print(f"[SUCCESS] Created session: {self.session_id}")
                            resp.success()
                        else:
                            print(f"[ERROR] No session_id in response: {data}")
                            resp.failure("No session_id in response")
                    else:
                        print(f"[ERROR] Upload failed: {resp.status_code} - {resp.text}")
                        resp.failure(f"Upload failed: {resp.status_code}")
                        
                        # Retry upload if attempts remaining
                        if self.upload_attempts < self.max_upload_attempts:
                            print(f"[RETRY] Upload attempt {self.upload_attempts + 1}/{self.max_upload_attempts}")
                            time.sleep(5)
                            self.upload_video()
                            
        except Exception as e:
            print(f"[ERROR] Exception during upload: {str(e)}")
            if self.upload_attempts < self.max_upload_attempts:
                time.sleep(5)
                self.upload_video()

    @task(10)  # High frequency task
    def health_check(self):
        """Health check endpoint"""
        with self.client.get("/health", catch_response=True) as resp:
            if resp.status_code == 200:
                resp.success()
            else:
                resp.failure(f"Health check failed: {resp.status_code}")

    @task(8)  # Frequent polling
    def poll_processing_status(self):
        """Poll processing status until complete"""
        if not self.session_id or not self.video_uploaded:
            return
            
        if self.processing_complete:
            return  # Don't poll if already complete
            
        with self.client.get(f"/processing-status/{self.session_id}", 
                           catch_response=True) as resp:
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    status = data.get("status")
                    progress = data.get("progress", 0)
                    
                    if status == "completed":
                        self.ready_for_download = True
                        self.processing_complete = True
                        print(f"[COMPLETE] Session {self.session_id} finished (100%)")
                    elif status == "processing":
                        print(f"[PROGRESS] Session {self.session_id}: {progress}%")
                    elif status == "failed":
                        print(f"[FAILED] Session {self.session_id} processing failed")
                        resp.failure("Processing failed")
                    
                    resp.success()
                except json.JSONDecodeError:
                    resp.failure("Invalid JSON response")
            else:
                resp.failure(f"Status check failed: {resp.status_code}")

    @task(3)  # Less frequent
    def get_session_details(self):
        """Get session details only after completion"""
        if not self.session_id or not self.ready_for_download:
            return
            
        with self.client.get(f"/session-details/{self.session_id}", 
                           catch_response=True) as resp:
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    total_products = data.get("total_products", 0)
                    defective_count = data.get("defective_count", 0)
                    print(f"[DETAILS] Session {self.session_id}: {total_products} products, {defective_count} defective")
                    resp.success()
                except json.JSONDecodeError:
                    resp.failure("Invalid JSON response")
            elif resp.status_code == 404:
                resp.failure("Session details not found")
            else:
                resp.failure(f"Session details failed: {resp.status_code}")

    @task(2)  # Low frequency, resource intensive
    def download_video(self):
        """Download video only after processing is complete"""
        if not self.session_id or not self.ready_for_download:
            return
            
        # Add some randomness to avoid all users downloading simultaneously
        if random.random() > 0.3:  # Only 30% chance to download
            return
            
        with self.client.get(f"/download-video/{self.session_id}", 
                           catch_response=True, timeout=60) as resp:
            if resp.status_code == 200:
                video_size = len(resp.content)
                print(f"[DOWNLOAD] Video for {self.session_id}: {video_size} bytes")
                resp.success()
            elif resp.status_code == 404:
                resp.failure("Video not found")
            elif resp.status_code == 400:
                resp.failure("Video not ready for download")
            else:
                resp.failure(f"Video download failed: {resp.status_code}")

    @task(2)  # Low frequency
    def download_csv(self):
        """Download CSV only after processing is complete"""
        if not self.session_id or not self.ready_for_download:
            return
            
        # Add some randomness to avoid all users downloading simultaneously
        if random.random() > 0.4:  # Only 40% chance to download
            return
            
        with self.client.get(f"/download-csv/{self.session_id}", 
                           catch_response=True) as resp:
            if resp.status_code == 200:
                csv_size = len(resp.content)
                print(f"[DOWNLOAD] CSV for {self.session_id}: {csv_size} bytes")
                resp.success()
            elif resp.status_code == 404:
                resp.failure("CSV not found")
            else:
                resp.failure(f"CSV download failed: {resp.status_code}")


class WebSocketUser(HttpUser):
    """Separate user class for WebSocket testing"""
    wait_time = between(3, 6)
    
    def on_start(self):
        """Initialize WebSocket session"""
        self.session_id = f"ws_{random.randint(1000, 9999)}"
        self.frames_sent = 0
        self.max_frames = 10
        
    @task(5)
    def health_check(self):
        """Health check for WebSocket users too"""
        self.client.get("/health")
        
    @task(1)  # Low frequency WebSocket simulation via HTTP
    def simulate_websocket_workflow(self):
        """Simulate WebSocket workflow using HTTP endpoints"""
        # Note: This is a simplified simulation since Locust doesn't handle WebSockets well
        # In a real WebSocket test, you'd use a different tool like websocket-client
        
        # Just test the health endpoint as a placeholder
        # Real WebSocket testing would require a different approach
        with self.client.get("/health", catch_response=True) as resp:
            if resp.status_code == 200:
                resp.success()
            else:
                resp.failure("WebSocket simulation health check failed")


class AdminUser(HttpUser):
    """User that performs administrative tasks"""
    wait_time = between(5, 10)  # Longer wait times
    weight = 1  # Lower weight, fewer admin users
    
    @task(10)
    def health_check(self):
        """Admin health checks"""
        self.client.get("/health")
    
    @task(1)
    def check_random_session_status(self):
        """Check status of random session IDs (will mostly fail, testing error handling)"""
        random_session = f"admin_{random.randint(1000, 9999)}"
        with self.client.get(f"/processing-status/{random_session}", 
                           catch_response=True) as resp:
            if resp.status_code == 404:
                resp.success()  # Expected behavior
            else:
                resp.failure(f"Unexpected status code: {resp.status_code}")


# Configure user classes and their weights
class MixedWorkloadUser(HttpUser):
    """Main user class with mixed workload"""
    
    # Set different user classes with weights
    tasks = [VideoUser, AdminUser]
    
    # VideoUser will have higher weight (more common)
    # AdminUser will have lower weight (less common)
    
    wait_time = between(1, 4)


# Usage instructions:
# Run with: locust -f locustfile.py --host=http://localhost:8000
# 
# For different scenarios:
# - Light load: 10 users, spawn rate 2/sec
# - Medium load: 50 users, spawn rate 5/sec  
# - Heavy load: 100+ users, spawn rate 10/sec
#
# Monitor these metrics:
# - Response times for each endpoint
# - Failure rates (should be low)
# - Requests per second
# - Video processing completion rates