from hub import fetch, license_of


def main():
    info = fetch("gpt2")
    print(info["id"], info["downloads"])
    print(license_of(info))


if __name__ == "__main__":
    main()
