from cryptography.fernet import Fernet

# Generate a new random key
key = Fernet.generate_key()
print(key.decode())  # Print the key to save it
