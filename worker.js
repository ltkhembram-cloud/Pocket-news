export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const catParam = (url.searchParams.get("c") || "top").toLowerCase();

    const FEEDS = {
      top: {
        label: "TOP",
        url: "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en",
      },
      ind: {
        label: "INDIA",
        url: "https://news.google.com/rss/headlines/section/topic/NATION?hl=en-IN&gl=IN&ceid=IN:en",
      },
      wld: {
        label: "WORLD",
        url: "https://news.google.com/rss/headlines/section/topic/WORLD?hl=en-IN&gl=IN&ceid=IN:en",
      },
      tech: {
        label: "TECH",
        url: "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-IN&gl=IN&ceid=IN:en",
      },
      spt: {
        label: "SPORTS",
        url: "https://news.google.com/rss/headlines/section/topic/SPORTS?hl=en-IN&gl=IN&ceid=IN:en",
      },
    };

    const activeCat = FEEDS[catParam] ? catParam : "top";
    const feedInfo = FEEDS[activeCat];

    const clientHeaders = {
      "Content-Type": "text/html; charset=us-ascii",
      "Cache-Control": "no-cache, no-store, must-revalidate",
      "Pragma": "no-cache",
      "Expires": "0",
    };

    // ১. Cloudflare Edge Cache চেক
    const cacheKeyUrl = new URL(url.origin + "/cache_v2/" + activeCat);
    const cacheKey = new Request(cacheKeyUrl.toString());
    const cache = caches.default;

    let cachedRes = await cache.match(cacheKey);
    if (cachedRes) {
      const cachedHtml = await cachedRes.text();
      return new Response(cachedHtml, { headers: clientHeaders });
    }

    // ২. Google News RSS থেকে খবর, সোর্সের নাম ও আসল লিংক সংগ্রহ
    let stories = [];
    try {
      const rssRes = await fetch(feedInfo.url, {
        headers: { "User-Agent": "Mozilla/5.0" },
      });
      const xml = await rssRes.text();
      stories = parseRssItems(xml, 4);
    } catch (e) {
      return new Response(
        renderHtml(activeCat, feedInfo.label, ["* Network error fetching news feed. Press 0 to retry."], []),
        { headers: clientHeaders }
      );
    }

    if (stories.length === 0) {
      return new Response(
        renderHtml(activeCat, feedInfo.label, ["* No headlines available right now. Press 0 to retry."], []),
        { headers: clientHeaders }
      );
    }

    // ৩. Groq API দিয়ে বিস্তারিত পকেট সামারি তৈরি (সোর্সের নামসহ)
    let bullets = [];
    if (env.GROQ_API_KEY) {
      bullets = await summarizeWithGroq(env.GROQ_API_KEY, stories);
    }

    // Fallback: AI ফেইল করলে সরাসরি RSS শিরোনাম ও সোর্স দেখানো
    if (bullets.length === 0) {
      bullets = stories.map(
        (s, idx) => `* [${idx + 1}] ${sanitizeAscii(s.title)} (Via ${sanitizeAscii(s.source)})`
      );
    }

    // ৪. আল্ট্রা-লাইট HTML ওয়েবপেজ তৈরি ও ২০ মিনিট ক্যাশ
    const finalHtml = renderHtml(activeCat, feedInfo.label, bullets, stories);
    const responseToCache = new Response(finalHtml, {
      headers: {
        "Content-Type": "text/html; charset=us-ascii",
        "Cache-Control": "public, max-age=1200",
      },
    });
    ctx.waitUntil(cache.put(cacheKey, responseToCache));

    return new Response(finalHtml, { headers: clientHeaders });
  },
};

function parseRssItems(xml, limit) {
  const items = [];
  const itemRegex = /<item>([\s\S]*?)<\/item>/g;
  let match;
  while ((match = itemRegex.exec(xml)) !== null && items.length < limit) {
    const block = match[1];
    const titleMatch = block.match(/<title>(?:<!\[CDATA\[)?([\s\S]*?)(?:\]\]>)?<\/title>/);
    const linkMatch = block.match(/<link>([\s\S]*?)<\/link>/);
    const descMatch = block.match(/<description>(?:<!\[CDATA\[)?([\s\S]*?)(?:\]\]>)?<\/description>/);
    const sourceMatch = block.match(/<source[^>]*>(?:<!\[CDATA\[)?([\s\S]*?)(?:\]\]>)?<\/source>/);

    if (titleMatch) {
      let rawTitle = decodeEntities(titleMatch[1]);
      let sourceName = sourceMatch ? decodeEntities(sourceMatch[1]).trim() : "Google News";

      const lastDash = rawTitle.lastIndexOf(" - ");
      if (lastDash > 0) {
        if (!sourceMatch) sourceName = rawTitle.substring(lastDash + 3).trim();
        rawTitle = rawTitle.substring(0, lastDash);
      }

      let rawDesc = descMatch ? decodeEntities(descMatch[1]) : "";
      rawDesc = rawDesc.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
      const rawLink = linkMatch ? linkMatch[1].trim() : "";

      items.push({
        title: rawTitle.trim(),
        desc: rawDesc,
        source: sourceName,
        link: rawLink,
      });
    }
  }
  return items;
}

async function summarizeWithGroq(apiKey, stories) {
  const storyText = stories
    .map((s, i) => `Story [${i + 1}] (Source: ${s.source}):\nHeadline: ${s.title}\nDetails: ${s.desc}`)
    .join("\n\n");

  const prompt =
    "Write 4 informative, crisp news briefs for a 2G keypad phone screen based ONLY on these stories.\n" +
    "Rules:\n" +
    "- Plain ASCII English ONLY (no emojis, no markdown **, no special quotes).\n" +
    "- Start each brief with '* [1] ', '* [2] ', '* [3] ', '* [4] ' matching the story number.\n" +
    "- Explain WHAT happened, WHERE, and HOW in 2 clear sentences (22-28 words), and end each brief with '(Via SourceName)'.\n" +
    "- Use rich news vocabulary without inventing any facts or numbers.\n" +
    "- Output ONLY the 4 bullet paragraphs separated by a blank line.\n\n" +
    "Stories:\n" +
    storyText;

  const models = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"];

  for (const model of models) {
    try {
      const body = {
        model: model,
        messages: [
          {
            role: "system",
            content: "You are a concise news editor for a 2G micro-browser. Output only plain ASCII bullet briefs with source attribution.",
          },
          { role: "user", content: prompt },
        ],
        temperature: 0.25,
        max_tokens: 1200,
      };
      if (model.includes("gpt-oss")) {
        body.reasoning_effort = "low";
      }

      const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(body),
      });

      if (!res.ok) continue;
      const data = await res.json();
      const rawOut = (data.choices?.[0]?.message?.content || "").trim();
      if (!rawOut) continue;

      const cleanOut = sanitizeAscii(rawOut);

      // Number Guard: আসল খবরের বাইরের কোনো সংখ্যা AI বানিয়েছে কি না যাচাই
      const sourceNums = new Set((storyText.match(/\d+(?:\.\d+)?/g) || []));
      const outNums = cleanOut.match(/\d+(?:\.\d+)?/g) || [];
      const hasHallucinatedNum = outNums.some((n) => !sourceNums.has(n));
      if (hasHallucinatedNum) continue;

      const lines = cleanOut
        .split(/\n\s*\n/)
        .map((b) => b.replace(/\s+/g, " ").trim())
        .filter((b) => b.length > 10);

      if (lines.length >= 2) {
        return lines.map((l) => (l.startsWith("*") ? l : "* " + l));
      }
    } catch (e) {
      continue;
    }
  }
  return [];
}

function renderHtml(activeCat, label, bullets, stories) {
  const ts = Math.floor(Date.now() / 1000);
  const istTime = new Date(Date.now() + 5.5 * 3600 * 1000)
    .toISOString()
    .substring(11, 16);

  const bulletHtml = bullets.map((b) => `<p>${escapeHtml(b)}</p>`).join("");

  // একদম নিচে আসল খবরের সোর্স লিংকগুলো (ক্লিকেবল, কিন্তু ছোট লেবেলসহ)
  let sourceLinksHtml = "";
  if (stories && stories.length > 0) {
    const links = stories
      .filter((s) => s.link)
      .map(
        (s, i) =>
          `<a href="${escapeHtml(s.link)}">[${i + 1}]${escapeHtml(sanitizeAscii(s.source).substring(0, 12))}</a>`
      )
      .join(" ");
    if (links) {
      sourceLinksHtml = `<hr><small>Sources (Google RSS): ${links}</small>`;
    }
  }

  return `<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=128">
<title>PocketNews</title>
</head>
<body>
<b>POCKETNEWS [${label}]</b><br>
<a href="/?c=top&t=${ts}" accesskey="1">1Top</a> 
<a href="/?c=ind&t=${ts}" accesskey="2">2Ind</a> 
<a href="/?c=wld&t=${ts}" accesskey="3">3Wld</a> 
<a href="/?c=tech&t=${ts}" accesskey="4">4Tech</a> 
<a href="/?c=spt&t=${ts}" accesskey="5">5Spt</a>
<hr>
${bulletHtml}
${sourceLinksHtml}
<hr>
<a href="/?c=${activeCat}&t=${ts}" accesskey="0">[0]Refresh</a> IST:${istTime}
</body>
</html>`;
}

function sanitizeAscii(str) {
  return str
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201C\u201D]/g, '"')
    .replace(/[\u2013\u2014]/g, "-")
    .replace(/\*\*/g, "")
    .replace(/[^\x20-\x7E\n]/g, "")
    .trim();
}

function decodeEntities(str) {
  return str
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&apos;/g, "'");
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}