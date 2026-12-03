
import wikipedia


def search_wikipedia(query):
    try:
        wikipedia.set_lang("en")

        results = wikipedia.search(query, results=3)

        if not results:
            return "No Wikipedia results found."

        page = wikipedia.page(results[0], auto_suggest=False)

        return {
            "title": page.title,
            "summary": page.summary[:1500],
            "url": page.url
        }

    except wikipedia.exceptions.DisambiguationError as error:
        return {
            "message": "The search is ambiguous.",
            "suggestions": error.options[:5]
        }

    except wikipedia.exceptions.PageError:
        return "Wikipedia page not found."

    except Exception as error:
        return f"Wikipedia search error: {error}"
