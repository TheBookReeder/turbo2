FROM python:3.11.6

WORKDIR /app

# Copy the main script into the container at /app
COPY . .

COPY /requirements.txt .

RUN pip install -r requirements.txt

EXPOSE 5053

CMD ["python", "test.py"]


