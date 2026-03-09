from google_auth_oauthlib.flow import InstalledAppFlow

flow = InstalledAppFlow.from_client_config(
    {
        "installed": {
            "client_id": "450599550421-2tipbqpeveul6mtsgkjsheamuu39o65q.apps.googleusercontent.com",
            "client_secret": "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",
            "redirect_uris": ["http://localhost:8080/"],
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
        }
    },
    scopes=[
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.send",
    ],
)
creds = flow.run_local_server(port=8080, access_type="offline", prompt="consent")
print("REFRESH TOKEN:", creds.refresh_token)