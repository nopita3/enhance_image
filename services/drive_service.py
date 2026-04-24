import os
import io

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload

SCOPES = ["https://www.googleapis.com/auth/drive"]


class DriveService:
    def __init__(self, credentials_path="credentials.json", token_path="token.json"):
        self.credentials_path = credentials_path
        self.token_path = token_path
        self.service = None

    def authenticate(self):
        creds = None
        if os.path.exists(self.token_path):
            creds = Credentials.from_authorized_user_file(self.token_path, SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    self.credentials_path, SCOPES
                )
                creds = flow.run_local_server(port=0)

            with open(self.token_path, "w") as token:
                token.write(creds.to_json())

        self.service = build("drive", "v3", credentials=creds)

    def is_authenticated(self):
        return self.service is not None

    def list_images(self, folder_id):
        query = f"'{folder_id}' in parents and (mimeType contains 'image/')"
        results = (
            self.service.files()
            .list(
                q=query,
                spaces="drive",
                fields="files(id, name, mimeType)",
                pageSize=500,
            )
            .execute()
        )
        return results.get("files", [])

    def download_file(self, file_id, dest_path):
        request = self.service.files().get_media(fileId=file_id)
        with open(dest_path, "wb") as fh:
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()

    def upload_file(self, file_path, folder_id, name=None):
        name = name or os.path.basename(file_path)
        file_metadata = {"name": name, "parents": [folder_id]}
        media = MediaFileUpload(file_path, resumable=True)
        result = (
            self.service.files()
            .create(body=file_metadata, media_body=media, fields="id, webViewLink")
            .execute()
        )
        return result

    def list_folders(self):
        query = "mimeType='application/vnd.google-apps.folder' and trashed=false"
        results = (
            self.service.files()
            .list(q=query, spaces="drive", fields="files(id, name)", pageSize=100)
            .execute()
        )
        return results.get("files", [])
