from flask import Flask, render_template

# Initialize Flask app
app = Flask(__name__)
app.debug = True

print("Flask app starting...")

@app.route("/")
def home():
    print("Home route accessed!")
    return render_template("index.html")

if __name__ == "__main__":
    print("Starting server...")
    app.run(host='0.0.0.0', port=8080, debug=True)
