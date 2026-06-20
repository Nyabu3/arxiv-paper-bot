import arxiv
import os
import time
from pathlib import Path
from dataclasses import dataclass
import urllib.request

PAPERS_DIR = Path(__file__).parent.parent / "data" / "papers"
PAPERS_DIR.mkdir(parents=True, exist_ok=True)

@dataclass
class PaperMeta:
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    pdf_path: Path
    url: str
    published:str


def fetch_papers(query: str, max_results=10) -> list[PaperMeta]:
    client = arxiv.Client()
    search = arxiv.Search(query=query,
                          max_results=max_results,
                          sort_by=arxiv.SortCriterion.SubmittedDate
    )
    papers = []
    i = 1
    for result in client.results(search):
        url = result.pdf_url
        arxiv_id = url.split("/")[-1]
        pdf_path = Path(PAPERS_DIR / f"{arxiv_id}.pdf")
        title = result.title
        published = str(result.published.date())


        print(f"{i}. {title} \nPublished Date: {published}")

        i += 1
        if not pdf_path.exists():
            try:
                urllib.request.urlretrieve(url, str(pdf_path))
                time.sleep(0.5)
            except Exception as e:
                print("Unable to download pdf")

        papers.append(PaperMeta(arxiv_id=arxiv_id,title=title,
                                authors=[a.name for a in result.authors],
                                abstract=result.summary, pdf_path=pdf_path,
                                url=url,
                                published=published
                      ))

    return papers

def list_cached_papers() -> list[Path]:
    return sorted(PAPERS_DIR.glob("*.pdf"))




