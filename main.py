import uvicorn

def main():
    print("Starting Retrieval Augmented QA System...")
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

if __name__ == "__main__":
    main()
