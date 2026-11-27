import os
import urllib.request

# 你的视频 ID 列表
pups = [
    "2m78jPG", "pn1e9TO", "MQCIwzT", "udLK6FS", "ZNem5o3",
    "DS2IZ6K", "aydRUz8", "MVUdQYK", "kLvno0p", "wScLiVz",
    "Z0TII8i", "F1SChho", "9hRi2jN", "lvzRF3W", "fqHxOGI",
    "1xeUYme", "6tVqKyM", "CCxZ6Wr", "lMW0OPQ", "wHVpHVG",
    "Wj2PGRl", "HlaTE8H", "k5jALH0", "3V37Hqr", "Eq2uMTA",
    "Vy9JShx", "g9I2ZmK", "Nu4RH7f", "sWp0Dqd", "bRKfspn",
    "qawCMl5", "2F6j2B4", "fiJxCVA", "pCAIlxD", "zJx2skh",
    "2Gdl1u7", "aJJAY4c", "ros6RLC", "DKLBJh7", "eyxH0Wc",
    "rJEkEw4"
]

output_dir = "mp4"
os.makedirs(output_dir, exist_ok=True)

# 伪装成浏览器的 User-Agent，绕过 403 拦截
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

print(f"开始下载，共计 {len(pups)} 个视频，将保存至 ./{output_dir}/ 目录...\n")

for i, pup in enumerate(pups, 1):
    url = f"https://openpuppies.com/mp4/{pup}.mp4"
    file_path = os.path.join(output_dir, f"{pup}.mp4")
    
    try:
        print(f"[{i}/{len(pups)}] 正在下载: {pup}.mp4 ...", end="", flush=True)
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as response, open(file_path, 'wb') as out_file:
            out_file.write(response.read())
        print(" 成功")
    except Exception as e:
        print(f"\n  -> 下载失败 {pup}.mp4，错误原因: {e}")

print("\n全部下载任务完成！")