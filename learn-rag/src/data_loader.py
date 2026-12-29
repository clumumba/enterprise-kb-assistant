from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader, CSVLoader

data_dir = Path(__file__).resolve().parent.parent / "data"
supported_suffixes = {".txt", ".pdf", ".csv"}

def load_document(file_path: str | Path):
    path = Path(file_path)
    if not path.is_absolute():
        path = data_dir / path

    if path.is_dir():
        all_documents = []
        for file in path.glob("*"):
            if file.is_file() and file.suffix.lower() in supported_suffixes:
                all_documents.extend(load_document(file))
        return all_documents

    if not path.is_file():
        raise FileNotFoundError(f"File or directory not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".txt":
        loader = TextLoader(str(path))
    elif suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix == ".csv":
        loader = CSVLoader(str(path))
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    return loader.load()

if __name__ == "__main__":
    documents = load_document(data_dir)
    print(f"Loaded {len(documents)} documents")